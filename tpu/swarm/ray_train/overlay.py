"""Explicit source overlays for opt-in features, isolated by digest."""
import hashlib
import json
from pathlib import Path
import shutil

FILES = (
    "skyrl/backends/tunix_backend.py",
    "skyrl/backends/lora_init.py",
    "skyrl/backends/stacked_lora.py",
    "skyrl/tinker/loss_fns.py",
    "skyrl/tinker/types.py",
    "skyrl/tinker/api.py",
    "skyrl/tinker/engine.py",
    "tpu/run_ttd_ensemble.py",
    "tpu/vllm_tpu_server.py",
    "third_party/discover/ttt_discover/rl/ensemble.py",
    "third_party/discover/ttt_discover/rl/multi_lora.py",
    "third_party/discover/ttt_discover/rl/multi_lora_request.py",
    "third_party/discover/ttt_discover/tinker_utils/completers.py",
)

ARENA_FILES = (
    "tpu/run_ttd_ensemble.py",
    # The frozen client's ray_train package shadows the executor bundle's
    # package. Ship task definitions/cleanup plus legacy actor compatibility
    # so both drivers and workers import the same grading implementation.
    "tpu/swarm/ray_train/__init__.py",
    "tpu/swarm/ray_train/grader_actor.py",
    "tpu/swarm/ray_train/grader_tasks.py",
    "tpu/swarm/ray_train/grader_child.py",
    "tpu/swarm/ray_train/process.py",
    "tpu/pallas_arena/__init__.py",
    "tpu/pallas_arena/judge/__init__.py",
    "tpu/pallas_arena/judge/client.py",
    "tpu/pallas_arena/judge/collect.py",
    "tpu/pallas_arena/judge/timing.py",
    "tpu/pallas_arena/judge/observation.py",
    # Ray tasks are imported from this frozen source on the grader host too.
    # Include the subprocess judge and its transitive imports, not only the
    # client transport. Otherwise the standalone self-test can pass while the
    # training client's child cannot import ray_pool/worker/child_runner.
    "tpu/pallas_arena/judge/ray_pool.py",
    "tpu/pallas_arena/judge/worker.py",
    "tpu/pallas_arena/judge/grader.py",
    "tpu/pallas_arena/judge/gates.py",
    "tpu/pallas_arena/judge/child_runner.py",
    "tpu/pallas_arena/judge/cache.py",
    "tpu/pallas_arena/judge/aot_gate.py",
    "tpu/pallas_arena/judge/problems/__init__.py",
    "tpu/pallas_arena/judge/problems/base.py",
    "tpu/pallas_arena/judge/problems/rg_lru.py",
    "tpu/pallas_arena/rl/__init__.py",
    "tpu/pallas_arena/rl/task.py",
    "tpu/pallas_arena/rl/env.py",
    "tpu/pallas_arena/rl/seed_rglru.py",
)

SMOKE_FILES = (
    'tpu/run_ttd_ensemble.py',
    'third_party/discover/ttt_discover/rl/ensemble.py',
    'third_party/discover/ttt_discover/tinker_utils/completers.py',
    'third_party/discover/ttt_discover/rl/sampler_mismatch.py',
)

PROBLEM_PROMPT_FILES = {
    "erdos_min_overlap": "third_party/discover/examples/erdos_min_overlap/env.py",
    "ac_inequalities": "third_party/discover/examples/ac_inequalities/env.py",
    "circle_packing": "third_party/discover/examples/circle_packing/env.py",
    "kakeya_thin_triangles": "tpu/science/kakeya_env.py",
}

NATIVE_FILES = {"skyrl/tinker/dispatch.py", "skyrl/tinker/extra/external_inference.py",
                "skyrl/tinker/extra/skyrl_train_inference_forwarding.py", "skyrl/tinker/types.py", "skyrl/tinker/api.py", "skyrl/backends/vllm_sampling.py",
                "skyrl/backends/native_completion.py", "third_party/discover/ttt_discover/rl/train.py",
                "third_party/discover/ttt_discover/rl/resume.py",
                "third_party/discover/ttt_discover/tinker_utils/completers.py",
                "third_party/discover/ttt_discover/rl/sampler_mismatch.py"}

ADAPTIVE_PWC_FILE = "third_party/discover/ttt_discover/rl/train.py"
ANSWER_ONLY_FILE = "third_party/discover/ttt_discover/tinker_utils/dataset_builder.py"
INIT_STATE_SEED_FILE = "third_party/discover/ttt_discover/tinker_utils/sampler.py"
BORROWING_FILES = {'tpu/run_ttd_ensemble.py', 'tpu/swarm/ray_train/__init__.py',
                   'third_party/discover/ttt_discover/tinker_utils/renderers.py',
                   'tpu/swarm/ray_train/borrowing_phase.py'}
# Client-side grading transport (local Ray pool + leased farms) and the math
# executor it dispatches; shipped whenever a profile declares grading families.
GRADING_FILES = {'tpu/swarm/ray_train/__init__.py', 'tpu/swarm/ray_train/events.py',
                 'tpu/swarm/ray_train/request_protocol.py',
                 'tpu/science/__init__.py', 'tpu/science/grading_transport.py', 'tpu/science/grading_dedup.py',
                 'tpu/science/math_grade.py', 'tpu/science/math_runner.py', 'tpu/science/farm_resources.py', 'tpu/science/core_pool.py',
                 'tpu/science/cgroup_limits.py', 'tpu/science/unit.py', 'tpu/science/rewards.py', 'tpu/science/cpu_slots.py', 'tpu/science/worker.py',
                 'tpu/science/routing_resources.py', 'tpu/science/placement_resources.py', 'tpu/science/placement_runtime.py',
                 'third_party/discover/ttt_discover/environments/sandbox_reward_evaluator.py',
                 'third_party/discover/ttt_discover/tinker_utils/dataset_builder.py',
                 'third_party/discover/examples/ac_inequalities/env.py',
                 # Erdős returns its triple through the flat sandbox wrapper.
                 'third_party/discover/examples/erdos_min_overlap/env.py',
                 # The kakeya family: client env, sandboxed runner, its Ray task and the shared validator.
                 'tpu/science/kakeya_env.py', 'tpu/science/kakeya_grade.py', 'tpu/science/kakeya_runner.py',
                 'tpu/science/kakeya_verify.py', 'tpu/science/isolation.py', 'tpu/science/unit.py',
                 'tpu/science/feedback.py',
                 # feedback.py / grading_transport.py / worker.py import these on the AHC and routing paths.
                 'tpu/science/routing_suite.py', 'tpu/science/ahc.py', 'tpu/science/ahc_ray.py',
                 'tpu/science/ahc_resources.py', 'tpu/science/cpu_class.py'}
DATABASE_FILES = {"skyrl/tinker/db_models.py"}
# Opt-in (client_env TTD_ENGINE_DB_RETRY=1): engine that retries 'database is locked' instead of exiting, for trainers
# whose tinker.db sits on a slow shared disk (OD v4-64 head, 2026-11-10).
ENGINE_DB_RETRY_FILES = {"skyrl/tinker/engine.py"}
CHECKPOINT_FILES = {"skyrl/utils/checkpoint_mirror.py"}
# The updated backend also returns per-datum trainer/sampler logprob summaries.
REPEATED_KV_FILES = {"skyrl/backends/tunix_backend.py", "skyrl/backends/lora_init.py",
                     "skyrl/backends/sampler_mismatch.py"}
WARMUP_FILES = REPEATED_KV_FILES | {"skyrl/backends/backward_warmup.py", "tpu/swarm/ray_train/warmup_contract.py"}

SCIENCE_FILES = {'tpu/run_ttd_ensemble.py', 'third_party/discover/ttt_discover/rl/resume.py'} | {
    'tpu/science/' + name for name in (
        '__init__.py', 'bootstrap.py', 'seed_pool.py', 'training_env.py', 'feedback.py', 'training_setup.py', 'ray_cpu.py', 'worker.py',
        'routing.py', 'routing_suite.py', 'routing_parallel.py', 'routing_resources.py', 'core_pool.py', 'manifests/routing-v1.json', 'contracts.py', 'rewards.py', 'isolation.py', 'cgroup_limits.py', 'cpu_slots.py',
        'placement_ray.py', 'placement_resources.py', 'grading_dedup.py', 'placement_slots.py', 'placement_task.py', 'fast_proxy_deployment.py', 'challenge_seed_fast_proxy.py', 'challenge_contract.py',
        'seed_routing.py', 'challenge_seed.py', 'challenge_seed_jax.py', 'requirements-cpu.lock',
        'prompts/rendered/routing.txt', 'prompts/placement-jax-v6e.txt',
        'prompts/placement-jax-cpu.txt', 'prompts/placement-fast-proxy-cpu-v1.txt',
        'placement_suite_guard.py', 'placement_warm_start.py',
        'prompts/placement-fast-proxy-cpu-ibm17-v2.txt', 'prompts/placement-fast-proxy-cpu-ibm17-v3.txt')}

# AHC (ALE-Bench) client env + grader: shipped when a profile runs or grades AHC, so an AHC run can sit on an
# older base bundle. The toolchain itself comes from the science-ahc tarball (package_training.AHC_BUNDLE_SHA256).
AHC_FILES = {'tpu/science/' + name for name in (
    'ahc.py', 'ahc_ray.py', 'ahc_resources.py', 'ahc_readiness.py', 'cpu_class.py', 'ahc_run.c', 'prepare_ahc_host.sh', 'manifests/ahc-v1.json',
    'prompts/ahc/ahc024.txt', 'prompts/ahc/ahc024_seed_copy.cpp', 'prompts/ahc/ahc024_seed_rowcol.cpp',
    'prompts/ahc/ahc024_seed_rowcol.grade.json')}


def manifest(repo, config=None):
    names = set(FILES) if config is None or config.adapter_count > 1 else set()
    if config is not None and config.inference.require_lease:
        names.add("tpu/vllm_tpu_server.py")
    if config is not None and config.inference.external_pool_attestation:
        names.add("tpu/vllm_tpu_server.py")
    if config is not None and config.inference.hosts_per_engine > 1:
        names.add("tpu/vllm_tpu_server.py")
    # The updated backend imports the helper only for an explicitly enabled
    # warmup. Always ship the helper whenever that backend is selected.
    if config is not None and config.trainer.backward_warmup:
        names.update(WARMUP_FILES)
    if config is None or not config.inference_only:
        names.update(DATABASE_FILES)
        names.update(CHECKPOINT_FILES)
    if config is not None and not config.inference_only and config.client_env.get("TTD_ENGINE_DB_RETRY") == "1":
        names.update(ENGINE_DB_RETRY_FILES)
    if config is not None and config.is_recurrent_gemma:
        names.update(ARENA_FILES)
        names.update(SMOKE_FILES)  # Propagate fatal grader errors through the training loop.
    if config is not None and config.training_smoke:
        names.update(SMOKE_FILES)
    if config is not None and (config.science_task or config.grading_science_task):
        names.update(SCIENCE_FILES | set(SMOKE_FILES))
    if config is not None and (config.grading_families or config.grading_farm_transport):
        names.update(name for name in GRADING_FILES if (Path(repo) / name).is_file())
    if config is not None and (config.science_task == 'ahc' or 'ahc' in config.grading_families):
        names.update(AHC_FILES)
    native_kv_heads = {'qwen3.5-27b': 4, 'qwen3.8-27b': 4, 'muse-glimmer-30b': 2}
    if (config is not None and not config.inference_only
            and (config.attention_replay
                 or config.science_task and config.model_preset == "gemma4-31b"
                 or config.model_preset in native_kv_heads
                 and config.trainer.logical_kv_heads > native_kv_heads[config.model_preset])):
        # Gemma science runs need the same distributed-input backend as their
        # validated replay, even though they do not repeat native KV heads.
        names.update(REPEATED_KV_FILES)
    if config is not None and (config.has_problem_prompt_overlay or
            config.bootstrap_max_drafts and config.has_math_environment):
        names.add(PROBLEM_PROMPT_FILES[config.client_env["TTD_ENV"]])
    if config is not None and config.has_adaptive_pwc_overlay:
        names.add(ADAPTIVE_PWC_FILE)
    if config is not None and config.has_answer_only_overlay:
        names.add(ANSWER_ONLY_FILE)
        # Carry the validated Ray pipeline/shutdown-compatible ensemble path
        # into full runs as well as one-step smokes.
        names.update(SMOKE_FILES)
    if config is not None and config.inference.native_thinking_budget and not config.inference_only:
        names.update(NATIVE_FILES | set(SMOKE_FILES))
    if config is not None and config.borrows_inference:
        names.update(BORROWING_FILES | REPEATED_KV_FILES)
    if config is not None and config.client_env.get("TTD_INIT_STATE_SEED"):
        # Seeded start states (index-th state: seed*1000+index); runs without the variable keep the base sampler.
        names.add(INIT_STATE_SEED_FILE)
    return {name: hashlib.sha256((Path(repo) / name).read_bytes()).hexdigest() for name in sorted(names)}


def identity(directory):
    path = Path(directory) / "manifest.json"
    if not path.is_file():
        raise RuntimeError("this feature requires a built, pinned source overlay")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(directory, destination):
    directory, destination = Path(directory), Path(destination)
    records = json.loads((directory / "manifest.json").read_text())
    allowed = [set(FILES), set(ARENA_FILES), set(FILES) | set(ARENA_FILES),
               set(SMOKE_FILES), set(SMOKE_FILES) | set(ARENA_FILES)]
    # Each mathematical task gets only its own prompt file. Erdős retains
    # the pinned base-bundle prompt and does not receive either override.
    for name in PROBLEM_PROMPT_FILES.values():
        allowed.extend([base | {name} for base in [set(), *allowed[:5]]])
    allowed.extend([base | {ADAPTIVE_PWC_FILE} for base in [set(), *allowed]])
    allowed.extend([base | {ANSWER_ONLY_FILE} for base in [set(), *allowed]])
    allowed.extend([base | NATIVE_FILES | set(SMOKE_FILES) for base in [set(), *allowed]])
    allowed.extend([base | DATABASE_FILES for base in [set(), *allowed]])
    allowed.extend([base | CHECKPOINT_FILES for base in [set(), *allowed]])
    allowed.extend([base | SCIENCE_FILES | set(SMOKE_FILES) for base in [set(), *allowed]])
    allowed.extend([base | REPEATED_KV_FILES for base in [set(), *allowed]])
    allowed.extend([base | WARMUP_FILES for base in [set(), *allowed]])
    allowed.extend([base | {"tpu/vllm_tpu_server.py"} for base in [set(), *allowed]])
    allowed.extend([base | BORROWING_FILES for base in [set(), *allowed]])
    allowed.extend([base | ENGINE_DB_RETRY_FILES for base in [set(), *allowed]])
    allowed.extend([base | {INIT_STATE_SEED_FILE} for base in [set(), *allowed]])
    grading ={name for name in GRADING_FILES if (directory / name).is_file()} or GRADING_FILES
    allowed.extend([base | grading for base in [set(), *allowed]])
    files = set(records)
    # manifest() adds AHC_FILES (toolchain prep script, sandbox launcher source, suite manifest, prompts, readiness
    # helper) to an AHC farm's / trainer's grading set; accept exactly that whole addition on top of the grading files.
    ahc_only = AHC_FILES - GRADING_FILES
    if ahc_only <= files and grading <= files:
        files -= ahc_only
    if files not in allowed:
        raise RuntimeError("unexpected source overlay file set")
    for name, expected in records.items():
        source = directory / name
        if source.is_symlink() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"source overlay checksum mismatch: {name}")
    for name in records:
        target = destination / name
        if target.is_symlink():
            raise RuntimeError(f"refusing source overlay through symlink: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directory / name, target)
