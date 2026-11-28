# agent/newenvs merge status

Integration branch for MOMO's new environments. Base: `worktree-train-faster` @ `da34d826` (the live tvg/MOMO
code, about 211 commits ahead of `agent/rq4-release`). Only committed work is merged. Nothing here is deployed.

| Source | Head merged | Commits in | Not in (uncommitted at merge time) |
|---|---|---|---|
| `worktree-train-faster` (base) | `da34d826` | everything up to "inference.cancel_inflight_on_commit" | |
| `worktree-train-faster` (update) | `bda7941d` | the reviewed cancel_inflight_on_commit fixes `5881c7ed`, `619132da`, `45692fc4`, `bda7941d`, the only commits after `da34d826` (merge `3776d78e`, no conflicts) | |
| `worktree-train-faster` (update) | `d131f55e` | grading_only (engine-less assigned-host grading farm) + math slot cap 80 (160 grading_only) (merge `9f39d71e`; one conflict in config.py `_validate_grading`: the new math cap replaces the 64 check between the AHC box check and the Kakeya cap, both kept) | |
| `agent/ahc024-grader` | `91576928` | `6defc114` WIP checkpoint, `3a9aa2fe` probe grader + `feedback.ahc_extract_code`, `7aae2131` overlay ships the AHC grader files, `91576928` SMT-sibling refusal for 1-vCPU-per-case boxes | none (worktree clean) |
| `agent/kakeya-grader` | `a786f6e6` | `306bf6aa` Kakeya-128 family (sandboxed runner, bounded JSON results, exact recheck, client env), `16e75070` 300 s budget, exit-class/wall-time metrics, offline probe grader (merge `2b506556`); `e80073d3` probe grader refuses duplicate input file names, `a786f6e6` probe summary counts valid programs below AlphaEvolve / the HorizonMath record (merge `22cfcac9`, no conflicts) | none (worktree clean at `a786f6e6`) |
| discover `agent/newenvs` | `bc05f96` | see the submodule section | |
| `agent/tinker-inkling-erdos` (2 client commits, cherry-picked 2026-11-28) | `67a422ed`, `edef388b` | `2f4834e9` (= `67a422ed`: `TTD_ENSEMBLE_MODELS` accepts `model\|renderer\|tag` for Tinker ids with ':'), `f62303d3` (= `edef388b`: `run_ttd_ensemble` skips the Ray `connect()` for `tpu.science.training_env` envs when `RAY_ADDRESS` is unset) | both commits' `tpu/tinker_inkling/launch_run.sh` hunks: that directory does not exist on this branch (modify/delete conflict, resolved by dropping it). Only `tpu/run_ttd_ensemble.py` changes. |

## Conflicts resolved

AHC merge (`db038a86`): `tpu/science/training_env.py` `candidate_prompt` keeps train-faster's signature
(`value=None`) and its prompt-style helpers above it, with the AHC branch unchanged at the top of the function.
config.py, grading_service.py, grading_transport.py, feedback.py and overlay.py merged without conflicts.

Kakeya merge (`2b506556`), the registration points both branches extend:
- `config.py`: `GRADING_FAMILIES = ('math', 'routing', 'placement', 'ahc', 'kakeya')`; the default family slots
  keep both the AHC box and the Kakeya entry; `AHC_BOX` and `CONSTRUCTION_ENVS` both kept.
- `grading_transport.py`: `DEFAULT_TIME_CAPS` has `'ahc': 240` and `'kakeya': 390`; `LocalRayPool` dispatches both.
- `grading_service.py`: both dispatch branches and both readiness probes.
- `seed_bootstrap.py` `TASKS` and `run_ttd_ensemble.py` `_ENVS`: `science_ahc` and `kakeya_thin_triangles`.
- `feedback.py`: both `feedback_limit` branches; AHC renderer and prompt, then the Kakeya renderer.

Train-faster's code paths are unchanged (`grading_only` and the rest come from the base). The AHC family is
farm-only: `bootstrap.workload_resources` gives trainer hosts `grading_math` / `grading_kakeya` tokens only, as the
two branches wrote it.

## Submodule third_party/discover = bc05f96 (agent/newenvs of the shared discover repo)

    bc05f96  Merge the train-faster discover pin (8980b00) into agent/newenvs
    a1770f7  Native path sends forced_thinking_transition = model close + TTD_ANSWER_CUE (integrator)
    5635eea  train-ink's line (release pin fb8cd48 + 23 commits, up to TTD_ANSWER_CUE)
    8980b00  train-faster's pin (fb8cd48 + 4 commits: iclr-rebut snapshot, frozen adapter tar)

The two lines diverged from `fb8cd48` (train-ink's 23 commits do NOT fast-forward from `8980b00`). The merge keeps
train-ink's side in all four conflicts (Erdős record env, streamed fb batching, answer cue helpers, start-state
direction text). Defaults that differ from what `8980b00` did, unconditionally:
- `remove_mask` zeroes the advantages of injected (mask 0) tokens before dropping the mask (train-ink 946d8d0):
  the forced close + cue are no longer trained.
- start-state prompts print the true improvement direction ("lower is better" when minimizing) unless
  `TTD_STATE_PROMPT_LEGACY=1`.
Everything else new is behind env switches.

The SkyRL side of the cue (`7d763bbc`): SDK patch field, API types, futures replay, both forwarding routes, the
vLLM sampling backend, and the reviewed native-contract fingerprints (helpers now pinned too).

## Tests

    PYTHONPATH=. uv run --isolated --extra dev --extra jax --extra tinker --extra ray \
        --with-editable third_party/discover pytest -q -p no:cacheprovider <files>

- graders: `tpu/science/tests/test_ahc.py tests/tpu_swarm/test_kakeya_grader.py tests/tpu_swarm/test_kakeya_probe.py`:
  126 passed, 6 skipped (bubblewrap / toolchain).
- cue end to end + native suites (test_native_answer_cue, test_native_thinking_budget, test_native_training,
  test_native_external_transport, tests/tinker/test_external_dispatch): 190 passed, 2 skipped, 1 failed. The failure,
  `test_native_training.py::test_reject_unsupported_native_min_thinking_and_tp2_model`, fails the same way on the
  train-faster base `da34d826` (pre-existing).
- registry: `tpu/newenvs/tests/test_registry.py` 13 passed.
- after the final Kakeya merge (`22cfcac9`): graders + registry + cue end to end + overlay imports, 158 passed,
  7 skipped.
- broad run (tests/tpu_swarm, tpu/science/tests, tests/tinker; without test_tunix_lora_mix, test_pool_reconciliation
  and test_tasks, which need tunix / sky / tpuswarm installed): 114 failed or errored at `34020ccd`. All of those
  were rerun on the base `da34d826` (discover `8980b00`): 111 fail there too (environment-bound: tunix, megatron,
  fsdp, Tinker connectivity, sky, systemd). The 3 that failed only here were fixed in the follow-up commit:
  `test_overlay_grading_imports` (x2): feedback.py, grading_transport.py and worker.py now import the AHC/Kakeya
  modules, so `overlay.GRADING_FILES` ships routing_suite + ahc*, and `build.GRADING_BUNDLE_FILES` ships the
  kakeya_* / ahc* graders, isolation.py, ahc_run.c and manifests/ahc-v1.json.
  `test_runtime_parity::test_native_contract_rejects_unreviewed_client_changes[method]` mutated text that the
  helper refactor removed; it now mutates `_native_group`'s transition, and a new `[helper]` case mutates
  `_close_and_cue_tokens`. After the fix, the 30 build/overlay/grading test files: 532 passed; the 11 that fail
  also fail on the base.
- discover (`uv run --isolated --with pytest pytest tests/` in discover-newenvs): 167 passed, 14 skipped.

- after the train-faster update (`3776d78e`): test_commit_cancel, test_remote_only and the 19 other test files that
  import serving / borrowing / multi_borrowing / generation_jobs, plus registry, graders, cue end to end and overlay
  imports: 549 passed, 7 skipped, 4 failed. Three of those also fail on the base `da34d826`. The fourth,
  `test_inference_borrowing.py::test_phase_hook_releases_on_failure`, fails the same way on pure `bda7941d`. It is
  order-dependent: the test monkeypatches `httpx.AsyncClient` before `borrowing_phase` lazily imports tinker, which
  subclasses it. It passes when tinker is already imported (as in the full-suite run). Neither the test nor
  borrowing_phase.py changed.

- after the grading_only merge (`9f39d71e`) + `tests/tpu_swarm/test_newenvs_farm_grading.py`: a grading_only farm
  hosts Kakeya at one core per grade (156 = 180 - 24 service CPUs; slots_per_host 0 sizes it from the host pool,
  memory-bound when GiB is short), the Kakeya cap 256 holds with grading_only, and AHC's 65-CPU box sits next to it.
  Suites: farm-grading config + service, registry, graders, overlay imports, cue end to end: 203 passed, 7 skipped.

- Kakeya slot rule (Fable B3), commit after `b4f01fef`: one Kakeya grade = one physical core with its SMT sibling
  idle. `core_pool.try_acquire/acquire(physical=True)` locks every hyperthread of the chosen cores (one NUMA node
  when possible), pins to the core's first thread, and skips cores shared with a service CPU; `kakeya_grade` admits
  that way (`PHYSICAL_CORES`). `Config.for_host(cpus, memory, threads_per_core)` sizes host-sized Kakeya slots by
  physical cores (v5p 104 - 24 = 80, v6e 90 - 24 = 66), and the bootstrap refuses more Kakeya slots than whole pool
  cores. The earlier `test_newenvs_farm_grading` figure of 156 counted hyperthreads; it is now 66 on v6e.
  Tests: `tests/tpu_swarm/test_core_pool_physical.py` (synthetic v5p/v6e sysfs). The two Kakeya admission tests'
  `core_pool.acquire` stubs now take `physical` and require it. Registry: on-prem `TTD_REJECT_TRUNCATED=1`
  (user decision), Inkling 0. Affected suites (core pool, bootstrap users, farm grading config/service, registry,
  graders, overlay imports, cue end to end): 297 passed, 7 skipped.

- AHC on physical cores + per-CPU-class time hook (commit after `b2cd1290`). v6e EPYC 9B14 has SMT (90 / 180,
  sibling n + 90, one NUMA node), so the AHC branch's "refuse SMT boxes" (`91576928`) is replaced. AHC boxes now
  take `box_cores = program_cpus // threads_per_core` physical cores through `core_pool.acquire(physical=True,
  single_node=True)`: one core per case and for the coordinator, siblings locked idle, the box inside one NUMA node.
  `ahc.evaluate(physical=True)` treats each CPU as a core; direct runs use whole cores inside the box; SMT hosts are
  graded, never refused. The default AHC family is 1 box per host. The bootstrap refuses AHC boxes that do not fit
  single NUMA nodes. On a grading-only v5p host that is 2 nodes x 40 whole cores, so the 64-slot box does not fit
  there; 32-slot boxes (2 per host) do. Time hook: `tpu/science/cpu_class.py` maps the host's CPU model to a class
  (EPYC 9B14 = reference 1.0, Xeon 8481C = 1.0 until calibration, `SCIENCE_TIME_RATIO_<CLASS>` overrides). AHC's
  time limit, wall kill and CPU rlimit scale by it (`ahc.timed_contract`), with the ratio in the grade cache key when
  it is not 1. Kakeya's eval timeout (300 s) scales the same way. Grades record class, model, ratio and effective
  limits. Ray: physical-core grades book 2 Ray CPUs per core (`core_pool.RAY_CPUS_PER_CORE`). An AHC box is 130 Ray
  CPUs and a Kakeya grade 2. `cpu_class.py` ships with the grading files, the bundle and the AHC overlay. Tests:
  synthetic v5p / v6e sysfs and cpuinfo in `test_core_pool_physical.py`; `test_ahc.py`'s SMT refusal test is
  replaced by one that grades SMT boxes. Affected suites: every failure is one that also fails on the base.

- Fable phase-1 review fixes (2026-11-28, `fable_phase1_spec.md` P1-P4, S1, S3, S4 + the np.trapz follow-up):
  - config: the adaptive estimator is allowed for `science_ahc`; a single-host remote-only trainer is a valid AHC
    science shape; an AHC trainer must set `SCIENCE_AHC_SLOTS` to its farm family's width (default family 33 CPUs /
    36 GiB = 32 slots; `ahc_contract_from_env` and `ahc_resources.contract` default to 32 too).
  - registry: AHC `SCIENCE_AHC_SLOTS=32`; Kakeya `TTD_EVAL_BACKEND` is `hybrid` on-prem and `farm` for Inkling
    (never `local`); `profile_fields` declares grading explicitly (Kakeya: 56 physical-core slots, 48 service CPUs,
    the one layout for trainers and Inkling's grading-only farms, `kakeya_grading()`; AHC: the 33/36 family,
    farm_only); `run_list` emits each run's client env with `TTD_EXPLICIT_LORA_SEED=1`, `TTD_M0_LORA_SEED`,
    `SKYRL_RUN_ID`; campaign bucket us-east5 (`CAMPAIGN['bucket']`), `build_profile(template, ...)` rewrites
    template bucket paths and sets per-model HF / compile caches; prompt sha256 per problem.
  - bootstrap: farm_only hosts skip the physical-core gates (an AHC trainer routes grades, holds no box).
  - Kakeya prompt (client only): + "Runtime: Python 3.11, numpy 2.4, scipy 1.17. Use np.trapezoid (np.trapz was
    removed)."; prompt sha256 dfa305da... (probe) -> 5734b611846cea92b3c243989186fddfd0a24aab0413c28716a9ab64804eeec0.
    AHC prompt unchanged (464feaf6..., = the probe).
  - Kakeya preamble (grader hash): `np.trapz = np.trapezoid` when numpy lacks it, for all models.
  - Admission load: every Kakeya and AHC grade records `admission_load` (busy whole cores / CPUs at admission).
  - `package_training.AHC_BUNDLE_SHA256 = 69ec4e6f...` (staged in us-east5 by train-faster; URL from the profile
    bucket, which the registry sets to us-east5).
  - `tpu/newenvs/regrade_kakeya_probe.sh`: regrade the four Kakeya probe files on a grading host with the farm venv
    (numpy 2.4.6 checked) under core-pool physical admission (`probe_grade_kakeya --pool`).
  - Grader hash (`grading_service.grader_sha256` over tpu/science, client-only modules excluded):
    0e740f7f421223b9654055f213b20c5758f1b7041fb7e09f1d6015c5c3906fb3 at `80cf28cb` ->
    cf59ad8fd06c1eff1fd8cf017cc524888063e968764f46b1a0df76da5ca12f3e with these fixes.
  - Affected suites (core pool, bootstrap users, farm grading, grader transport/tasks, science training/package,
    registry, all of tpu/science/tests, both graders, overlay imports, cue end to end): 391 passed, 8 skipped,
    8 failed; all 8 also fail on the base `da34d826`.
  - Tests: `test_registry.py` builds and validates all 18 on-prem phase-1 trainer Configs from the seedctl v5p
    template (+ their client environment) and the 6 Inkling client envs; refuses AHC widths != 32; prompt shas;
    the np.trapz alias; admission-load records.

- Inkling client cherry-picks (2026-11-28, `2f4834e9`, `f62303d3`; requested by train-ink: the frozen 41fa430c tree
  could not run Inkling-2-Mini). `git diff 41fa430c HEAD` touches only `tpu/run_ttd_ensemble.py` (+6/-2), which is
  not in tpu/science: grader hash unchanged (`cf59ad8f...` full, `24d0b9fd...` slim Kakeya package). On-prem clients
  are unaffected: `commands.client_environment` always sets `RAY_ADDRESS`, and a ':' spec still splits on ':'.
  Tests (registry, test_kakeya_grader, test_kakeya_probe, test_ahc, test_runtime_parity, test_overlay_grading_imports,
  test_native_answer_cue, test_newenvs_farm_grading): 256 passed, 7 skipped, 3 failed. All 3 fail the same way on
  `41fa430c`: test_runtime_parity::test_all_profiles_preserve_legacy_chunked_prefill_emission (committed
  `*.json.changes.json` files with `source_profile`, from 2c84dd7c) and two test_kakeya_probe end-to-end tests that
  time out real sandboxed candidates on the loaded della-vis1 (one of them passed on the 41fa430c rerun: timing).

- Kakeya readiness fixes (2026-11-28, `rq4-local/newproblems/launch/KAKEYA_READINESS_DIAG.md`; every Kakeya grade on
  the first hardware launch crashed in 0.28 s and was scored as the candidate's `resource_exceeded`):
  - `isolation.python_mounts` also binds every symlinked directory on the interpreter's link chain (uv venvs reach
    `bin/python` through `~/.local/share/uv/python/cpython-3.12-<plat>` -> `cpython-3.12.16-<plat>`; inside bwrap the
    minor-version link did not exist: `bwrap: execvp .../envs/controller/bin/python: No such file`). Placement uses
    the same helper; its tests pass.
  - `package_training.science_tasks` includes `kakeya` for farms (grading families) and for trainers whose grading
    families hold it; `science_preparation` installs bubblewrap for it (same apt line as placement / AHC) and exits
    the bootstrap if `bwrap` is still missing. Kakeya-only profiles still ship the generic grading package
    (`grading_science_task` has no 'kakeya'), so `package()` is not called for them.
  - `kakeya_runner.main` exits non-zero before `started.json` when `bwrap` is missing (-> "before the candidate
    started" = `GradingInfrastructureFailure`) and turns any runner exception into `status infra_error`;
    `kakeya_grade` maps a no-result runner exit with a Python traceback to `GradingInfrastructureFailure` instead of
    `resource_exceeded` / `UnitLimit`.
  - AHC checked: its sandbox runs compiled programs (no interpreter in bwrap), `prepare_ahc_host.sh` installs
    bubblewrap and runs a real reference grade before the farm is ready, and bwrap / worker failures already raise
    `AHCInfrastructureError` (`ahc.py`, `ahc_ray.py`). No change needed.
  - Tests: symlinked-interpreter mounts (unit + a real bwrap exec through a directory symlink), missing bwrap ->
    no start marker, runner exception -> infra_error, runner crash / infra_error after the start marker ->
    `GradingInfrastructureFailure`, bubblewrap preparation for Kakeya trainers and grading-only farms. Suites
    (registry, both graders, probe, farm grading, overlay imports, core pool, all of tpu/science/tests): 247 passed,
    7 skipped, 6 failed, all environment-bound (5 x cvxpy not installed in the test env, 1 timing-flaky Kakeya probe
    end-to-end test, as before).
  - Grader hash changes (all four files are in tpu/science): new campaign bundle.

- AHC readiness on SMT hosts (2026-11-28, from the 6iuv h00 AHC farm canary: `prepare_ahc_host.sh` readiness died
  with `ahc.py` "an AHC grade needs a coordinator core and at least one case core"). The readiness took
  `sorted(os.sched_getaffinity(0))[:3]` = CPUs 0, 1, 2 and graded with `physical=False`, which keeps only cores whose
  SMT siblings are inside the list; their siblings (v6e n + 90, v5p n + 104) were not, so no core was left.
  - new `tpu/science/ahc_readiness.py`: `readiness_cpus()` picks 3 whole physical cores (every hyperthread inside the
    affinity, via `core_pool.physical_cores` / `numa_nodes`) of one NUMA node (the fullest, its highest cores) and
    returns one run CPU per core; `box_cpus()` gives whole-core CPU lists (siblings included) for calibration boxes.
  - `prepare_ahc_host.sh` grades the reference with those CPUs and `physical=True`, as `ahc_ray.grade_ahc`'s box
    admission does (`core_pool.acquire(physical=True, single_node=True)` + `evaluate(physical=True)`); it records the
    CPUs in `.science/ahc-ready.json`.
  - `ops/ahc_calibrate.sh` built boxes from CPU-number ranges (48-112 holds no whole core on v6e): it now asks
    `ahc_readiness box` for whole cores (`FIRST_CORE` = whole-core index). `ahc.py`, `ahc_ray.py`, `worker.py` and the
    grading service readiness (Ray `grade_ahc`, pool admission) were already correct; `ops/probe_grade_ahc.py` groups
    the given CPUs into whole cores and exits loudly when too few. `test_ahc.py`'s CPU helper had the same slice: it
    now uses `readiness_cpus()` (cached) and `physical=True`.
  - `overlay.AHC_FILES` ships `ahc_readiness.py`. It is NOT in `build.GRADING_BUNDLE_FILES`, and no slim-package file
    changed, so the slim Kakeya hash is unchanged (`9bcc360b...`); the full tpu/science hash changes (new module):
    `9593b13b...` -> `019230d7650e247afab47358b3205033d431ef9f11d85c6e076e3dacba308813`.
  - Built as the AHC campaign bundle `tpuswarm-skyrl-newenvs-phase1-005d67ba.tar.gz` (sha256 `94c75f22...`), frozen
    tree SkyRL-newenvs-phase1-005d67ba; only the AHC profiles use it, Kakeya stays on 4700267c
    (rq4-local/newproblems/launch/BUNDLE.md).
  - Tests: `tpu/science/tests/test_ahc_readiness.py` (v6e 90 cores / sibling n + 90 / 1 node, v5p 104 / n + 104 /
    2 nodes, no SMT, no sysfs, a node without enough whole cores, evaluate's core split old vs new, calibration
    boxes) + test_ahc + test_core_pool_physical: 41 passed, 6 skipped (toolchain). Not run on hardware (user: the
    h00 canary relaunch is the real check).

- AHC source overlay install (2026-11-28, the 005d67ba h00 canary failed at `host.source_ready`: `overlay.install`
  "unexpected source overlay file set"). `manifest()` adds `AHC_FILES` for AHC farms/trainers, but no `allowed` set in
  `install()` contained the AHC-only files (prepare_ahc_host.sh, ahc_run.c, the suite manifest, prompts, and
  ahc_readiness.py), so every AHC host refused its overlay; 4700267c fails the same way (checked with the real
  h00 farm and phase1-ahc024-qwen-s1 profiles), it just never got that far. `install()` now accepts exactly
  `AHC_FILES - GRADING_FILES` on top of a full grading set. overlay.py is outside tpu/science: both grader hashes
  unchanged (full `019230d7...`, slim `9bcc360b...`). Test: `test_ahc.py::test_overlay_install_accepts_the_ahc_manifest`
  (AHC + routing manifests through `install()`); the real AHC farm, AHC trainer, Kakeya trainer and kgfarm profiles'
  manifests install with the fix.

## Re-merge later commits

    cd /scratch/gpfs/ZHUANGL/sk7524/SkyRL-Main-infer-newenvs
    bash tpu/newenvs/remerge_graders.sh --dry-run   # what would come in
    bash tpu/newenvs/remerge_graders.sh             # merge committed heads of both grader branches + run tests

Then update the table above. For a new discover commit: land it on discover `agent/newenvs` (worktree
/scratch/gpfs/ZHUANGL/sk7524/discover-newenvs), then `bash tpu/newenvs/sync_discover.sh` and commit the gitlink
together with any contract fingerprint update (`python -m tpu.swarm.ray_train.thinking_budget.contract
--print-method-hashes`, after reviewing the method diff).
