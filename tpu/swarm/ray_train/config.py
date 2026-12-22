"""Serializable configuration; no TPU, Ray or JAX imports in the controller.

Defaults reproduce the legacy v5p-32 cell launcher (tpu/jobman/cell_worker.sh,
tpu/launch_cell.sh, tpu/start_colocated_vllm_tinker.sh, tpu/start_vllm_tpu.sh)
for the same model: a profile that names only the model preset produces the
same vLLM command line, engine environment, trainer backend config and client
environment as a legacy cell. Every knob stays overridable per profile; the
2026-09-07 v4-64 profiles pin their earlier values explicitly so their runs are
unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class Ports:
    # Above SkyPilot workers (11002-19999), below Linux ephemeral ports.
    # Bootstrap validates the actual host ranges before starting Ray.
    ray: int = 24679
    dashboard: int = 24680
    client: int = 24681
    object_manager: int = 24700
    node_manager: int = 24701
    dashboard_agent: int = 24702
    dashboard_agent_grpc: int = 24703
    runtime_env: int = 24704
    metrics: int = 24705
    worker_min: int = 22000
    worker_max: int = 22999
    inference: int = 24800
    engine: int = 24801
    trainer: int = 24802
    trainer_jax: int = 24803
    trainer_tpu: int = 24804
    inference_tpu: int = 24805
    topology_jax: int = 24806
    topology_subset: int = 24807


def farm_ports(managed_job_id):
    """(HTTP port, first Ray port) of a farm placed by its SkyPilot managed job id; shared by the farm and discovery.

    HTTP 20000-23999; Ray in 200-port blocks at 25000-32399 (listeners at the base, up to 190 workers from base+10:
    a 64-core farm runs ~60 Ray workers). Both are below della's ephemeral range (32768+) and clear of the fixed
    TPU ports (24679-24807) and of Ray's default worker ports (10002-19999), which other users' Ray jobs use."""
    job = int(managed_job_id)
    return 20000 + job % 4000, 25000 + job % 37 * 200


# Ray's own listeners, in the order a moved Ray port block assigns them (Config.with_ports).
RAY_PORTS = ("ray", "dashboard", "client", "object_manager", "node_manager", "dashboard_agent",
             "dashboard_agent_grpc", "runtime_env", "metrics")


@dataclass(frozen=True)
class Cache:
    hf: str = ""
    hf_layout: str = "manifest"
    orbax: str = ""
    trainer_compile: str = ""
    inference_compile: str = ""
    inference_compile_seed: str = ""
    trainer_compile_seed: str = ""
    trainer_gib: int = 128
    inference_gib: int = 96
    reserve_gib: int = 128
    process_count: int = 4
    thread_count: int = 8
    slice_threshold: str = "0"
    sync_seconds: int = 60


GRADING_FAMILIES = ('math', 'routing', 'placement', 'ahc', 'kakeya', 'janestreet', 'craftax', 'zapbench')
# Older profiles and bundles call the math sandbox family 'ac2'.
FAMILY_ALIASES = {'ac2': 'math'}
# Default AHC box (tpu/science/ahc_resources.py): 64 one-core case slots plus a coordinator core.
# Campaign width (registry SCIENCE_AHC_SLOTS=32): 32 case cores + a coordinator, 36 GiB, so a box fits one v5p NUMA
# node beside a service block. The client's contract (SCIENCE_AHC_SLOTS) must match the farm family exactly.
AHC_SLOTS = 32
AHC_BOX = dict(program_cpus=AHC_SLOTS + 1, program_memory_gib=AHC_SLOTS + 4)
# Sandbox tasks whose programs run through the math executor (flat numeric results).
SANDBOX_ENVS = ('ac_inequalities', 'erdos_min_overlap')
# Construction tasks with their own grading family (sandboxed runner, bounded JSON results): TTD_ENV -> family.
# Kept apart from SANDBOX_ENVS so the math family and its grader stay exactly as live Erdős runs use them.
CONSTRUCTION_ENVS = {'kakeya_thin_triangles': 'kakeya', 'janestreet_online_update': 'janestreet',
                     'craftax_learner': 'craftax', 'zapbench_forecast': 'zapbench'}
# Math programs reserve 4 GiB in the core pool but are killed only above 8 GiB.
# The legacy grader enforced no memory limit at all (its Ray 1 GiB was only
# bookkeeping), so the headroom preserves that unbounded behaviour for the rare
# program that spikes, while admission still packs hosts by the 4 GiB norm.
# Science contracts (routing, placement) keep kill limit == reservation.
MATH_RESERVED_GIB, MATH_KILL_GIB = 4, 8
# Kakeya-128 candidates are single-threaded numpy (peak ~0.3 GiB): 1 CPU, 2 GiB reserved, killed above 4 GiB,
# so a v5p host (~2 GiB per CPU) fills every CPU with a slot.
KAKEYA_CPUS, KAKEYA_RESERVED_GIB, KAKEYA_KILL_GIB = 1, 2, 4
# Families whose grade takes whole physical cores with the hyperthread siblings idle (tpu.science.core_pool physical
# admission): host-sized slots count physical cores, not hyperthreads.
PHYSICAL_CORE_FAMILIES = ('kakeya', 'ahc')
# Jane Street grades on TPU chips, not host cores: one slot per chip (tpu.science.janestreet: a persistent worker per
# chip, supervised by the farm bootstrap). The Ray task only relays the source to the chip's worker socket.
JANESTREET_SLOTS, JANESTREET_CPUS, JANESTREET_GIB = 4, 1, 1
# Craftax grades on TPU chips too: one slot per chip; each grade is one child process (tpu.science.craftax.grade) that
# trains the candidate on 8 seeds on its chip. The Ray task holds one CPU; the child's compile uses host cores freely.
CRAFTAX_SLOTS, CRAFTAX_CPUS, CRAFTAX_GIB = 4, 1, 1
# ZAPBench grades on TPU v6e chips: one slot per chip; each grade is one child process (tpu.science.zapbench.grade) that
# trains the candidate forecaster for 1200 s. The Ray task holds one CPU and scores the predictions (~4 GiB).
ZAPBENCH_SLOTS, ZAPBENCH_CPUS, ZAPBENCH_GIB = 4, 1, 4


@dataclass(frozen=True)
class Grading:
    """CPU grading capacity on this profile's hosts (trainer or farm).

    ``families`` maps 'math' | 'routing' | 'placement' to
    ``{slots_per_host, cpus, memory_gib[, memory_max_gib]}``; memory_gib is
    reserved at admission, memory_max_gib is the kill limit. Unspecified keys take the family
    defaults (see ``Config.grading_families``). On an inference-only farm the
    families are served through the lease-fenced grading endpoints; on a
    trainer they bound the local Ray pool. ``farm_transport`` lets the
    trainer's client dispatch candidates to its leased farms as well.
    """
    families: dict = field(default_factory=dict)
    farm_transport: bool = False
    # Trainer only: grade nothing on the trainer's own hosts, only on leased / open farms (needs farm_transport).
    # For runs whose grades must all see one CPU type while the trainer sits on another (2026-11-22: circuit graded
    # on v6e hosts only, trainers on v5p hosts).
    farm_only: bool = False
    # Local AC2 grading also runs in a systemd-limited unit (parity with farms).
    local_systemd: bool = True
    # Infrastructure retries per grade before the candidate is dropped from its step (request protocol).
    max_infra_retries: int = 8  # 2026-11-04: 5 dropped whole generation groups during spot shortages
    queue_factor: int = 2
    max_requests: int = 4096
    result_retention_seconds: int = 900
    poll_seconds: float = 2.0
    long_poll_seconds: int = 20
    farm_refresh_seconds: int = 10
    stdout_limit_bytes: int = 16384
    # >0: this farm clamps every math grade's kill limit (eval_timeout_seconds) to at most this many seconds. Lets one
    # run use a longer limit on slower hosts (its own client spec) while its grades on other farms keep the standard one.
    math_max_timeout_s: int = 0
    # Host CPUs kept for engines/trainer/ingress/Ray; every other core forms
    # the shared grading pool (tpu.science.core_pool). 0 selects the default.
    service_cpus: int = 0
    # Grading pool GiB; 0 derives it from cache.reserve_gib (Config.grading_memory_gib).
    memory_gib: int = 0
    # A family declared with slots_per_host 0 is sized from the host it runs on
    # (Config.for_host): pool = allowed CPUs - service_cpus, job memory - service_memory_gib.
    service_memory_gib: int = 0
    # How a grade is confined: 'systemd' (sudo systemd-run units) or 'bwrap' (no-sudo units, tpu.science.unit).
    isolation: str = 'systemd'
    # On stop, dispatched grades may finish for this long before the rest are handed back as 'draining'
    # (a free retry for clients); 0 cancels open grades at once, as before.
    drain_seconds: int = 0
    # Stop (and so drain) this long before the host's known end (SKYRL_FARM_STOP_AT or the Slurm job's); 0 = never.
    time_limit_lead_seconds: int = 0


@dataclass(frozen=True)
class Trainer:
    # Legacy v5p-32 cell shape: one trainer host (4 chips, fsdp 4) and three
    # single-host engines. Multi-host trainers (gpt-oss) override these.
    hosts: int = 1
    tp: int = 1
    fsdp: int = 4
    process_bounds: str = "1,1,1"
    chip_bounds: str = "2,2,1"
    maxtext_model: str = "qwen3.5-27b"
    maxtext_spec: str = "maxtext @ git+https://github.com/SachinKonan/maxtext.git@0fd409939977ac0ab79a4e64d21730936f253567"
    stacked_lora_training: bool = False
    stacked_lora_verify: bool = False
    lora_rank: int = 32
    # Largest adapter rank the trainer backend accepts; 0 means lora_rank.
    # The learnable carried/fresh LoRA mix (skyrl.backends.lora_mix) stores
    # both halves in one rank-2r adapter, so it needs 2 x lora_rank here and
    # on the inference side.
    max_lora_rank: int = 0
    # Uniform training row length (TUNIX_UNIFORM_SEQ_LEN).
    sequence_length: int = 22528
    # MaxText max_target_length. Legacy qwen cells train 18432-token rows on a
    # 22528 MaxText length; 0 means "same as sequence_length".
    max_target_length: int = 0
    token_budget: int = 45056
    flce_tile: int = 512
    remat: str = "full"
    logical_kv_heads: int = 8
    # Legacy cell_worker.sh forwards these to every trainer.
    seq_buckets: str = "4096,8192,12288,16384,20480"
    minimal_fb_output: bool = True
    free_base_state: bool = True
    # Seed the (single) adapter's LoRA A from its requested seed (skyrl.backends.lora_init). Off: the backend
    # copies the seed-0 template once the base state is released and only logs 'LoRA seed N ignored'.
    independent_lora_init: bool = False
    # Opt in only after TPU validation for the model/mesh. Runs before rollout
    # generation and leaves weights, optimizer and gradient accumulators intact.
    backward_warmup: bool = False
    # Extra MaxText kwargs merged over the launcher-derived set (gpt-oss:
    # sparse_matmul/megablox; gemma: allow_split_physical_axes; muse: host
    # offload).
    maxtext_kwargs: dict = field(default_factory=dict)
    # Legacy qwen/gemma/muse kwargs carry tokamax splash attention; presets for
    # models that never ran with it (gpt-oss) turn it off.
    tokamax_splash: bool = True
    num_vocab_tiling: int = 64
    # Backend request fan-out to the engines (legacy VLLM_MAX_CONCURRENT_REQUESTS).
    max_concurrent_requests: int = 256
    # Adapter load retry policy (legacy VLLM_LORA_LOAD_RETRIES / _SLEEP_SEC).
    lora_load_retries: int = 3
    lora_load_retry_sleep: float = 2.0
    # Backend-side per-request timeout to the engines (legacy VLLM_REQUEST_TIMEOUT_SEC).
    request_timeout: int = 300
    # Require the orbax CHECKPOINT_COMPLETE marker (gpt-oss 120B conversion contract).
    ckpt_require_marker: bool = False
    # Extra exact pins installed with the MaxText fork. The legacy launcher adds
    # drjax next to MaxText because the d388 fork's DiLoCo sharding helper
    # imports it unconditionally on the model-creation path; the Qwen pin does
    # not need it, so it stays a preset choice rather than a global pin.
    extra_pins: list = field(default_factory=list)

    @property
    def effective_max_lora_rank(self):
        return self.max_lora_rank or self.lora_rank

    @property
    def effective_max_target_length(self):
        return self.max_target_length or self.sequence_length


SERVING_RUNTIMES = {"v0.23": "serving", "v0.32": "serving-v032"}   # runtime -> environment under <root>/envs
# Most adapters one lease may keep resident on a farm (inference.max_loras of a lease farm; default 1). The
# 2026-11-22 v4 Qwen engine test covered 8 (parity within the batch floor, -2 % tok/s, -17 % KV).
MAX_LEASE_LORAS = 8


@dataclass(frozen=True)
class Inference:
    # This is the backend validated by job 328, not native vLLM multi-host DP.
    backend: str = "ray_serve"
    tp: int = 4
    max_sequences: int = 128
    memory_utilization: float = 0.9
    max_model_length: int = 22528
    chunk_tokens: int = 8192
    max_lora_rank: int = 32
    # Hosts per vLLM engine. 1 = one single-host engine per inference host
    # (tp over its 4 chips). 2 = pipeline-parallel pairs: each host runs tp
    # over its own chips as an independent JAX cluster and vLLM's Ray executor
    # hands activations between the two (tpu-inference's TPU_MULTIHOST_BACKEND=ray
    # is pipeline parallelism, not cross-host tensor parallelism). gpt-oss-120b
    # needs 8 chips on 32 GiB v6e; 4 chips hold it on 95 GiB v5p.
    hosts_per_engine: int = 1
    # --external-inference-timeout-sec on the trainer API (legacy v5p-32 cell:
    # EXTERNAL_INFERENCE_TIMEOUT_SEC=7200; 21600 was the v4-64 launcher's).
    request_timeout: int = 7200
    restart_limit: int = 3
    # Discovery serves one published adapter at a time. Multi-adapter
    # experiments opt in explicitly with a larger value.
    max_loras: int = 1
    max_adapter_upload_bytes: int = 2 * 1024**3
    # Shared inference farms require an exclusive, expiring ingress lease.
    require_lease: bool = False
    # Legacy start_vllm_tpu.sh always passes --enable-prefix-caching and never
    # --enable-chunked-prefill; the 2026-09-07 profiles had the opposite.
    # Prefix caching now emits an explicit positive/negative flag; chunked
    # prefill retains the legacy omit-when-false behavior.
    prefix_caching: bool = True
    chunked_prefill: bool = False
    # Engine environment (legacy per-model values: qwen/gemma 0/0/0, muse 1/1/1).
    skip_precompile: bool = False
    batched_rpa_kernel: bool = False
    ragged_conv1d: bool = False
    tpu_backend: str = "torchax"
    model_impl: str = "vllm"
    limit_mm_per_prompt: str = '{"image":0,"video":0}'
    extra_args: list[str] = field(default_factory=list)
    # Controlled sampling seed. 0 (default) = a fresh random --seed per engine launch. N > 0 = engine slot s on
    # this host starts with --seed N * 1000 + 10 * h + s + 1 (h = host index among the inference hosts, 0 for a
    # single-host farm): a fixed starting key per run, distinct per engine (a shared
    # seed would give identical concurrent requests identical samples). Not bit-reproducible: tpu-inference
    # splits the key per decode step, so which numbers a request draws still depends on batching and timing.
    seed: int = 0
    # Added to the host index in the engine seed (seed*1000 + 10*(host_index + seed_host_offset) + slot + 1), so a
    # run's several single-host farms (each its own host 0) get distinct engine seeds.
    seed_host_offset: int = 0
    # Extra engine environment (e.g. MOE_REQUANTIZE_WEIGHT_DTYPE for gpt-oss).
    engine_env: dict[str, str] = field(default_factory=dict)
    custom_token_buckets: str = ""
    serialize_model_and_sampling: bool = False
    # Muse needs the native model registration plugin as well as LoRA plugins.
    # Remove the allow-list after applying inherited/profile environment values.
    unset_plugins: bool = False
    plugins: str = "lora_filesystem_resolver"
    native_thinking_budget: bool = False
    transformers_version: str = "5.8.0"
    # Serving stack: "v0.23" (vllm-tpu 0.23 + our tpu-inference fork, envs/serving) or "v0.32" (stock
    # vllm-tpu/tpu-inference 0.32 from PyPI, envs/serving-v032: hybrid GDN prefix caching with checkpoint
    # slots). Separate environments and compile caches; v0.32 farms need their own profiles.
    serving_runtime: str = "v0.23"

    @property
    def serving_env(self):
        return SERVING_RUNTIMES[self.serving_runtime]
    # "direct": the trainer round-robins straight to the engines and pushes
    # adapters to each one (legacy). "ingress": every request and adapter goes
    # through the Ray Serve ingress (the 2026-09-07 executor behaviour).
    routing: str = "direct"
    # Optional serving farms keyed by exact HF base-model ID. Empty is legacy.
    external_pool_urls: dict[str, list[str]] = field(default_factory=dict)
    external_pool_updates: bool = False
    external_pool_engines: int = 4
    # Raise only after accepting the farm's batching/concurrency validation.
    external_pool_max_n: int = 1
    external_pool_max_concurrent_requests: int = 1
    # Optional per-engine bound for a mixture of one- and four-engine farms.
    external_pool_requests_per_engine: int = 0
    external_pool_rpc_timeout: int = 3
    external_pool_prepare_timeout: int = 120
    external_pool_release_timeout: int = 15
    external_pool_lease_seconds: int = 300
    external_pool_heartbeat_seconds: int = 30
    external_pool_health_grace_seconds: int = 90
    # Existing clients retain per-phase borrowing. Migration profiles opt in.
    external_pool_lease_scope: str = "phase"
    external_pool_require_initial: bool = False
    # Prefer a reservation at startup, but never idle trainers indefinitely.
    external_pool_initial_wait_seconds: int = 300
    external_pool_scheduler: bool = False
    external_pool_attestation: bool = False
    farm_drain_timeout: int = 120
    # Remote-only trainers run zero local engines and lease 1..N farms at once
    # (tpu/swarm/ray_train/multi_borrowing.py). Existing profiles keep the
    # single-lease borrower and the two-URL candidate cap.
    remote_only: bool = False
    external_pool_target_leases: int = 1
    # Hold one farm for admission before the first sampling phase (trainers and frozen clients start generating at
    # once). False (local_notrain --driver ingress, set on the local ingress only): no lease outside a sampling
    # phase, so an ingress whose external driver has no work for it holds no farm.
    external_pool_admission_lease: bool = True
    # Hybrid jobs may borrow attested farms with different engine counts.
    external_pool_dynamic_engines: bool = False
    external_pool_candidate_limit: int = 2
    # Accepted farm serving-identity hashes. Empty means the first attested
    # farm's hash is learned and required from every later farm.
    external_pool_required_compatibility: list[str] = field(default_factory=list)
    external_pool_queue_alert_seconds: int = 60
    # Non-empty: only a supervisor presenting this group sees the trainer as
    # opted in or may replace its farm list. Every other supervisor watching
    # the same pool reads enabled=false and leaves the trainer alone, so it
    # cannot hand the trainer farms from another run or another region.
    external_pool_discovery_group: str = ""
    # Farm side: cancel in-flight work this long after a lease expires so an
    # abruptly lost trainer does not quarantine the farm.
    farm_cancel_grace_seconds: int = 5
    # Opt-in (MOMO-train): an adapter commit first cancels this ingress's in-flight generation and asks every held
    # farm lease to cancel its work (POST /skyrl/v1/lease/cancel_work), so the commit's drain returns in seconds
    # instead of after the slowest group. The client has already abandoned those groups. Farm side: an upload also
    # cancels the farm's own in-flight generation before its drain. Absent from serialized profiles unless set.
    cancel_inflight_on_commit: bool = False


@dataclass(frozen=True)
class ModelPreset:
    hf_model: str
    maxtext_model: str
    maxtext_spec: str
    member_spec: str
    learning_rate: str
    trainer: dict
    inference: dict
    client_context_window: int
    client_phase1_max_tokens: int


_QWEN_SPEC = "maxtext @ git+https://github.com/SachinKonan/maxtext.git@0fd409939977ac0ab79a4e64d21730936f253567"
_MUSE_SPEC = "maxtext @ git+https://github.com/SachinKonan/maxtext.git@4f65ba509"
_GPTOSS_SPEC = "maxtext @ git+https://github.com/SachinKonan/maxtext.git@d388c5478b18b2322ab36c032deb87b9a4ff065f"

# Zones each accelerator is launched in (first = default) and the TPU VM runtime.
# On-demand v4-64 pool, workers 0-5 (SkyPilot rank = TPU worker ID). Since 2026-11-01 (job 3275) the only
# group that forms a mesh is the 2x4x2 box on workers 2-5, bounds 1,2,2; the 1,1,4 and 1,1,2 groups abort.
# Measured (y,z) blocks: worker 5 (0,0), 3 (2,0), 2 (0,1), 4 (2,1). Listed by z then y: processes 0,1 are
# one z plane and 2,3 the other. Sky ranks 0 and 1 hold no chips and no grades; rank 0 keeps the Ray head,
# ingress and client, rank 1 is idle.
OD_V4_64_TRAIN_RANKS = (5, 3, 2, 4)
OD_V4_64_IDLE_RANKS = (0, 1)
# Workers 0,1 also form a 2x4 pair (bounds 1,2,1, proven 2026-11-01 next to job 3277), used by an SSH-launched
# assigned trainer while the pool's job holds the box. A pool job keeps the first 48 CPUs per NUMA order (its
# client's service block); its Ray head and client stay on worker 0, so the partition never reuses its ports.
OD_V4_64_PARTITION_IPS = ("10.130.0.68", "10.130.0.62")
OD_V4_64_POOL_SERVICE_CPUS = 48

ACCELERATOR_ZONES = {
    "tpu-v4-64": ("us-central2-b",),
    "tpu-v4-32": ("us-central2-b",),
    "tpu-v5p-32": ("us-east5-a",),
    "tpu-v5p-64": ("us-central1-a", "us-east5-a"),
    "tpu-v6e-32": ("asia-northeast1-b", "us-east5-b", "us-central1-b", "europe-west4-a"),
    "tpu-v6e-8": ("us-central1-b", "us-east5-b", "us-east1-d", "asia-northeast1-b", "europe-west4-a"),
    # Flex-start v6e-128 (pool tpuswarm-v6e128-east5a-flex), used over SSH as assigned hosts only:
    # single-host farms (4 chips) and two-host trainers (a vertical host pair, 1,2,1 x 2,2,1).
    "tpu-v6e-128": ("us-east5-a",),
    # Flex-start v5p-16 (pool tpuswarm-v5p16-east5a-flex), used over SSH as assigned hosts only:
    # each of its two hosts runs its own single-host trainer (4 chips, 1,1,1 x 2,2,1). us-central1-a: single hosts of
    # the borrowed flex v5p-128 (xin-t2vabl-adalnt-v5p-128-machine_1, user 2026-11-16), same 4-chip v5p host shape.
    "tpu-v5p-16": ("us-east5-a", "us-central1-a"),
}
ACCELERATOR_RUNTIME = {
    "tpu-v5p-16": "v2-alpha-tpuv5",
    "tpu-v4-64": "tpu-ubuntu2204-base",
    "tpu-v4-32": "tpu-ubuntu2204-base",
    "tpu-v5p-32": "v2-alpha-tpuv5",
    "tpu-v5p-64": "v2-alpha-tpuv5",
    "tpu-v6e-32": "v2-alpha-tpuv6e",
    "tpu-v6e-8": "v2-alpha-tpuv6e",
    "tpu-v6e-128": "v2-alpha-tpuv6e",
}

# Values transcribed from tpu/jobman/cell_worker.sh (model cases + pick_tiles)
# and tpu/launch_cell.sh (member spec, context, phase-1 budget). Single-trainer
# v5p-32 shapes; multi-host profiles override tp/fsdp/bounds.
PRESETS = {
    "qwen3.8-27b": ModelPreset(
        # Qwen3.8 uses Qwen3.5's architecture, but requires its own HF/Orbax weights.
        hf_model="Qwen/Qwen3.8-27B", maxtext_model="qwen3.5-27b", maxtext_spec=_QWEN_SPEC,
        member_spec="Qwen/Qwen3.8-27B:qwen3:qwen", learning_rate="1.5e-4",
        trainer=dict(sequence_length=18432, max_target_length=22528, token_budget=73728,
                     flce_tile=512, num_vocab_tiling=64),
        inference=dict(max_sequences=128, max_model_length=22528, chunk_tokens=8192,
                       limit_mm_per_prompt='{"image":0,"video":0}'),
        client_context_window=18432, client_phase1_max_tokens=13824),
    "qwen3.5-27b": ModelPreset(
        hf_model="Qwen/Qwen3.5-27B", maxtext_model="qwen3.5-27b", maxtext_spec=_QWEN_SPEC,
        member_spec="Qwen/Qwen3.5-27B:qwen3:qwen", learning_rate="1.5e-4",
        trainer=dict(sequence_length=18432, max_target_length=22528, token_budget=73728,
                     flce_tile=512, num_vocab_tiling=64),
        inference=dict(max_sequences=128, max_model_length=22528, chunk_tokens=8192,
                       limit_mm_per_prompt='{"image":0,"video":0}'),
        client_context_window=18432, client_phase1_max_tokens=13824),
    "gemma4-31b": ModelPreset(
        hf_model="google/gemma-4-31B-it", maxtext_model="gemma4-31b", maxtext_spec=_QWEN_SPEC,
        member_spec="google/gemma-4-31B-it:gemma4:gemma", learning_rate="4e-5",
        trainer=dict(sequence_length=10240, max_target_length=10240, token_budget=40960,
                     flce_tile=1024, num_vocab_tiling=32,
                     maxtext_kwargs={"allow_split_physical_axes": True}),
        inference=dict(max_sequences=32, max_model_length=16384, chunk_tokens=8192,
                       limit_mm_per_prompt='{"image":0,"audio":0,"video":0}',
                       extra_args=["--disable-chunked-mm-input"]),
        client_context_window=10240, client_phase1_max_tokens=6656),
    "muse-glimmer-30b": ModelPreset(
        # NOTE: legacy muse serves 2 x TP2 engines per host; the executor runs
        # one TP4 engine per host, so this preset is not byte-identical there.
        hf_model="meta-models/Muse-Glimmer-30B", maxtext_model="muse-glimmer-30b", maxtext_spec=_MUSE_SPEC,
        member_spec="meta-models/Muse-Glimmer-30B:muse_glimmer_high_reasoning:muse", learning_rate="4e-5",
        trainer=dict(sequence_length=18432, max_target_length=18432, token_budget=73728,
                     flce_tile=1024, num_vocab_tiling=32,
                     maxtext_kwargs={"parameter_memory_host_offload": True},
                     lora_load_retries=20, lora_load_retry_sleep=30.0, request_timeout=1800),
        inference=dict(max_sequences=64, max_model_length=22528, chunk_tokens=8192,
                       skip_precompile=True, batched_rpa_kernel=True, ragged_conv1d=True,
                       tpu_backend="jax", limit_mm_per_prompt="", transformers_version="",
                       unset_plugins=True),
        client_context_window=18432, client_phase1_max_tokens=13824),
    "gpt-oss-120b": ModelPreset(
        # Trainer: orbax export from the d388 MaxText fork with sparse expert
        # LoRA (docs/gpt-oss-mxfp4-lora.md). Inference: native MXFP4 checkpoint,
        # experts requantized at load; v5p has no FP8 MXU, so the requantize
        # dtype is the knob to try (fp8 storage first, bf16 fallback).
        hf_model="openai/gpt-oss-120b", maxtext_model="gpt-oss-120b", maxtext_spec=_GPTOSS_SPEC,
        member_spec="openai/gpt-oss-120b:gpt_oss_high_reasoning:gptoss", learning_rate="4e-5",
        trainer=dict(sequence_length=18432, max_target_length=18432, token_budget=36864,
                     flce_tile=512, num_vocab_tiling=64, tokamax_splash=False,
                     maxtext_kwargs={"sparse_matmul": True, "megablox": True,
                                     "allow_split_physical_axes": True},
                     ckpt_require_marker=True, extra_pins=["drjax==0.2.1"]),
        inference=dict(max_sequences=32, max_model_length=22528, chunk_tokens=8192,
                       limit_mm_per_prompt="",
                       engine_env={"MOE_REQUANTIZE_WEIGHT_DTYPE": "fp8",
                                   "MOE_REQUANTIZE_BLOCK_SIZE": "512",
                                   "USE_MOE_EP_KERNEL": "0"}),
        client_context_window=18432, client_phase1_max_tokens=13824),
}


@dataclass(frozen=True)
class Config:
    run_id: str
    accelerator: str
    hosts: int
    bucket: str
    base_bundle: str
    base_bundle_sha256: str
    model_preset: str = "qwen3.5-27b"
    # GCP zone the task targets; empty selects the accelerator's default
    # (ACCELERATOR_ZONES[accelerator][0]).
    zone: str = ""
    model: str = "Qwen/Qwen3.5-27B"
    root: str = "~/.cache/skyrl-ray"
    adapter_count: int = 1
    pooled_group_size: int = 32
    importance_cap: float = 2.0
    # Reviewed inventory files relative to ray_train/runtime_baselines. Empty
    # means record/reuse verification only, never a claim of legacy parity.
    runtime_baselines: dict[str, str] = field(default_factory=dict)
    # Explicit single-host partition of an existing on-demand v5p-64.
    # Never render this as a SkyPilot provisioning request.
    assigned_host_ips: list[str] = field(default_factory=list)
    physical_node: str = ""
    # Engine-less farm on an assigned TPU host (grading only): no engines, no model or caches, the chips stay untouched.
    grading_only: bool = False
    inference_only: bool = False
    inference_only_ranks: list[int] | None = None
    arena_samples: int = 0
    frozen_benchmark: dict = field(default_factory=dict)
    training_smoke: bool = False
    # Opt-in, pre-optimizer science seed discovery. Existing profiles stay unchanged.
    bootstrap_layers: int = 0
    bootstrap_all_hosts: bool = False
    bootstrap_only: bool = False
    bootstrap_max_drafts: int = 0
    bootstrap_fixed_budget: bool = False
    bootstrap_require_full_pool: bool = False
    bootstrap_seed: int | None = None
    bootstrap_target_valid: int = 512
    bootstrap_group_size: int = 16
    bootstrap_max_groups: int = 32
    # Explicit migration of a completed bootstrap; never permits regeneration.
    bootstrap_reuse_contract_sha256: str = ""
    bootstrap_reuse_pool_sha256: str = ""
    bootstrap_reuse_source_run_id: str = ""
    seed_pool_sha256: str = ""
    arena_service_only: bool = False
    arena_grader_rank: int | None = None
    # One independent base model on each inference rank, for arena comparisons.
    # Each entry specifies model_preset plus its own inference/cache overrides.
    arena_models: list[dict] = field(default_factory=list)
    arena_replicas_per_model: int = 1
    arena_concurrency: int = 8
    arena_max_tokens: int = 8192
    arena_thinking_tokens: int | None = None
    ports: Ports = field(default_factory=Ports)
    # Place this farm's HTTP and Ray ports by its SkyPilot managed job id (farm_ports), so several farms can share
    # a host and discovery knows the address. False: the fixed ports above (TPU farms).
    job_ports: bool = False
    systemd_runtime: bool = False
    # Prebuilt controller environment (default: <root>/envs/controller), for hosts that cannot install one.
    controller_env: str = ""
    systemd_port: int = 24900
    systemd_peer_timeout: int = 30
    systemd_shutdown_grace: int = 90
    # storage_reconcile.py: free-disk target for reclaiming other tasks' leftovers (at preflight and whenever the
    # heartbeat sees less), and its time budget per pass. 0 disables reclamation.
    storage_min_free_gib: int = 30
    storage_reconcile_timeout: int = 120
    max_restarts_on_errors: int = 0
    checkpoint_resume: bool = False
    # When true, every storage path must live inside `bucket`, and that bucket
    # must be in the job's own region: no cross-region reads or writes.
    single_bucket: bool = False
    # Region guard (region_guard.py, always on): bucket -> GCS location for buckets outside
    # region_guard.BUCKET_LOCATIONS, e.g. {"gs://my-bucket": "us-east5"} or a dual-region "nam4".
    bucket_locations: dict = field(default_factory=dict)
    # Datasets the launch seeds onto the host from a copy in the host's region instead of their fixed home bucket
    # (only "janestreet"); bootstrap refuses to start if the seeded copy is missing on the host.
    region_seeded: list = field(default_factory=list)
    # host.py writeback: GCS objects one host may write per rolling hour; above it writeback stops, an event is
    # logged and the WRITEBACK_CAPPED flag is raised (run dir + gs://<bucket>/writeback-capped/).
    writeback_cap_per_hour: int = 2000
    resume_min_checkpoint_step: int = 0
    # Explicit host scheduler capacity; zero preserves workload-specific defaults.
    ray_cpu_capacity: int = 0
    cache: Cache = field(default_factory=Cache)
    trainer: Trainer = field(default_factory=Trainer)
    inference: Inference = field(default_factory=Inference)
    log_seconds: int = 30
    setup_timeout: int = 7200
    ready_timeout: int = 3600
    checkpoint_cleanup_timeout: int = 600
    client_context_window: int = 18432
    client_phase1_max_tokens: int = 13824
    # TTD_ENSEMBLE_MODELS "model:renderer:tag" (from the preset unless set).
    client_member_spec: str = "Qwen/Qwen3.5-27B:qwen3:qwen"
    client_learning_rate: str = "1.5e-4"
    stacked_probe: bool = False
    # MOMO-train (2026-11-27): start the trainer + ingress (resumed from the run's restored tinker DB / checkpoint
    # state) and serve until stopped WITHOUT starting the tvg client; an external client (MOMO) drives the
    # training API and samples through the ingress. Serialized only when True (to_dict).
    serve_trainer_only: bool = False
    attention_replay: bool = False
    attention_replay_fixture: str = "gemma_attention_replay.json"
    # Legacy launch_cell.sh runs the client with HF_HUB_OFFLINE=0 and fetches
    # the tokenizer; the executor's restored snapshot can serve it offline.
    client_hf_offline: bool = False
    client_env: dict[str, str] = field(default_factory=dict)
    # Opt-in throughput setting; candidate CPU/RAM/time budgets are unchanged.
    science_routing_slots_per_host: int = 2
    science_routing_evaluator: str = 'serial-v1'
    # Opt-in CPU placement keeps historical TPU profiles reproducible.
    science_placement_backend: str = "tpu"
    science_placement_slots_per_host: int = 2
    science_placement_cpus_per_case: int = 4
    science_placement_memory_gib: int = 4
    science_placement_runtime: str = "legacy"
    # Extra environment for the trainer (Tinker API server) process only,
    # e.g. TUNIX_LORA_MIX_GAMMA. Applied after the launcher's own settings.
    trainer_env: dict[str, str] = field(default_factory=dict)
    grading: Grading = field(default_factory=Grading)
    retired_task_ids: list[str] = field(default_factory=list)
    retired_processes: dict = field(default_factory=dict)

    @property
    def science_task(self):
        return {"science_routing": "routing", "science_placement": "placement",
                "science_ahc": "ahc"}.get(self.client_env.get("TTD_ENV"))

    @property
    def science_host_setup(self):
        """The science task whose trainer-side setup runs (role split + reference grades on the slice's own hosts).
        None for AHC trainers that are farm-only or remote-only: split_roles/prepare/check_references only know
        routing and placement. A remote-only AHC trainer that grades on its own boxes still runs the trusted AHC
        readiness grade at host preparation (package_training -> prepare_ahc_host.sh), like the AHC farms.
        Routing parallel-v3 (one request per case) is farm-graded too: a farm-only parallel-v3 trainer holds no
        routing box, the routing farms run the readiness grade."""
        task = self.science_task
        if task == 'ahc' and (self.grading.farm_only or self.inference.remote_only):
            return None
        if self.science_routing_evaluator == 'parallel-v3' and self.grading.farm_only:
            return None
        return task

    @property
    def trainer_serves_grading(self):
        """A serve_trainer_only trainer (MOMO-train) has no client of its own: the grading families it declares
        (and not farm_only) are served to other runs over the farm grading endpoint, from the same host core
        pools, exactly like a farm's. A farm_only parallel-v3 routing trainer that sets routing slots_per_host
        explicitly also serves its routing pool (its own client still grades only on farms). Every other trainer
        grades for its own client only (unchanged)."""
        if self.inference_only or not self.grading_families:
            return False
        if self.grading.farm_only:
            return bool(self.science_routing_evaluator == 'parallel-v3' and self.grading.farm_transport
                        and (self.grading.families.get('routing') or {}).get('slots_per_host'))
        return self.serve_trainer_only

    @property
    def borrows_inference(self):
        return self.inference.external_pool_updates or bool(self.inference.external_pool_urls.get(self.model))

    @property
    def grading_farm_transport(self):
        """Whether the client-side grading transport may use leased farms."""
        return bool(self.grading.farm_transport)

    @property
    def grading_families(self):
        """Normalized {family: {slots_per_host, cpus, memory_gib}} with defaults."""
        parallel = self.science_routing_evaluator == 'parallel-v2'
        per_case = self.science_routing_evaluator == 'parallel-v3'  # one 1-CPU / 4-GiB box per suite case
        modern = self.science_placement_runtime == 'cpu300-4g-v1'
        defaults = {
            'math': dict(slots_per_host=16, cpus=2, memory_gib=MATH_RESERVED_GIB, memory_max_gib=MATH_KILL_GIB),
            'routing': dict(slots_per_host=self.science_routing_slots_per_host,
                            cpus=10 if parallel else 1 if per_case else 4,
                            memory_gib=12 if parallel else 4 if per_case else 8),
            'placement': dict(slots_per_host=self.science_placement_slots_per_host,
                              cpus=4, memory_gib=4 if modern else 8),
            # One AHC candidate = one box of 64 one-core case slots + a coordinator core (ahc_resources), each a
            # physical core with its sibling idle: one box per host (v5p 80 / v6e 66 whole cores on grading-only hosts).
            'ahc': dict(slots_per_host=1, cpus=AHC_BOX['program_cpus'], memory_gib=AHC_BOX['program_memory_gib']),
            'kakeya': dict(slots_per_host=16, cpus=KAKEYA_CPUS, memory_gib=KAKEYA_RESERVED_GIB,
                           memory_max_gib=KAKEYA_KILL_GIB),
            'janestreet': dict(slots_per_host=JANESTREET_SLOTS, cpus=JANESTREET_CPUS, memory_gib=JANESTREET_GIB),
            'craftax': dict(slots_per_host=CRAFTAX_SLOTS, cpus=CRAFTAX_CPUS, memory_gib=CRAFTAX_GIB),
            'zapbench': dict(slots_per_host=ZAPBENCH_SLOTS, cpus=ZAPBENCH_CPUS, memory_gib=ZAPBENCH_GIB),
        }
        declared = self.grading.families or {}
        if not declared and self.default_sandbox_grading:
            # Trainers grade sandbox programs through the shared core pool by
            # default, with the legacy local capacity (16 per host).
            declared = {'math': {}}
        elif not declared and self.default_construction_grading:
            declared = {CONSTRUCTION_ENVS[self.client_env['TTD_ENV']]: {}}
        result = {}
        for name, raw in declared.items():
            name = FAMILY_ALIASES.get(name, name)
            spec = dict(defaults.get(name, {}), **(raw or {}))
            spec.setdefault('memory_max_gib', spec.get('memory_gib'))
            result[name] = spec
        return result

    @property
    def default_sandbox_grading(self):
        """Erdős/AC trainers use the pooled sandbox grader unless a profile opts out."""
        return (not self.inference_only and self.systemd_runtime and not self.science_task
                and not self.is_recurrent_gemma and 'TTD_EVAL_BACKEND' not in self.client_env
                and self.client_env.get('TTD_ENV') in SANDBOX_ENVS)

    @property
    def default_construction_grading(self):
        """Kakeya-style trainers grade through their own family's pool unless a profile declares families."""
        return (not self.inference_only and self.systemd_runtime and not self.science_task
                and 'TTD_EVAL_BACKEND' not in self.client_env
                and self.client_env.get('TTD_ENV') in CONSTRUCTION_ENVS)

    @property
    def grading_science_task(self):
        """Science family this profile grades: from families (farm) or TTD_ENV (trainer)."""
        families = self.grading_families
        if 'routing' in families:
            return 'routing'
        if 'placement' in families:
            return 'placement'
        if 'ahc' in families:
            return 'ahc'
        return self.science_task

    def _validate_grading(self):
        g = self.grading
        families = self.grading_families
        if not isinstance(g.families, dict) or not set(g.families) <= set(GRADING_FAMILIES) | set(FAMILY_ALIASES):
            raise ValueError(f'grading.families keys must be a subset of {GRADING_FAMILIES}')
        if len({FAMILY_ALIASES.get(name, name) for name in g.families}) != len(g.families):
            raise ValueError('grading.families declares a family twice (math and its alias ac2)')
        keys = ('slots_per_host', 'cpus', 'memory_gib', 'memory_max_gib')
        for name, spec in families.items():
            if not set(spec) <= set(keys) or set(keys[:3]) - set(spec):
                raise ValueError(f'grading family {name} accepts slots_per_host, cpus, memory_gib, memory_max_gib only')
            if any(type(spec[k]) is not int or spec[k] < (0 if k == 'slots_per_host' else 1) for k in keys):
                raise ValueError(f'grading family {name} limits must be positive integers (slots 0: from the host)')
            if spec['memory_max_gib'] < spec['memory_gib']:
                raise ValueError(f'grading family {name}: memory_max_gib must be at least memory_gib')
            if name not in ('math', 'kakeya') and spec['memory_max_gib'] != spec['memory_gib']:
                raise ValueError(f'grading family {name}: science contracts kill at their reservation')
        if 'ahc' in families:
            from tpu.science.ahc_resources import contract as ahc_contract
            spec = families['ahc']
            box = ahc_contract(slots=spec['cpus'] - 1)
            if spec['memory_gib'] != box['program_memory_gib']:
                raise ValueError(f"grading family ahc: {spec['cpus']} CPUs (= {spec['cpus'] - 1} case slots + coordinator) "
                                 f"need memory_gib {box['program_memory_gib']}")
        # 80 (was 64): a 208-core v5p host has 160 grading cores after the 24 + 12 * engines service block = 80 x 2.
        # 160: an engine-less (grading_only) v6e-128 host has 180 - 24 = 156 grading cores = 155 x 1 + 1 placement.
        if 'math' in families and not (families['math']['slots_per_host'] <= (160 if self.grading_only else 80)
                                       and families['math']['cpus'] <= 8 and families['math']['memory_max_gib'] <= 64):
            raise ValueError('math grading: at most 80 slots (160 grading_only), 8 CPUs and 64 GiB per host')
        if 'janestreet' in families:
            spec = families['janestreet']
            if self.inference_only and not (self.grading_only and spec['slots_per_host'] == JANESTREET_SLOTS):
                # Every chip runs a grading worker (tpu.science.janestreet.settings.CHIP_WINDOWS): no engines.
                raise ValueError(f'janestreet grading: a grading_only farm with one slot per chip ({JANESTREET_SLOTS})')
        if 'craftax' in families:
            spec = families['craftax']
            # chips_per_host is 0 on a grading_only farm (it counts engine chips): use the host's physical chips.
            chips = 8 if self.accelerator == 'tpu-v6e-8' else 0 if self.accelerator == 'cpu' else 4
            if self.inference_only and not (self.grading_only and chips and spec['slots_per_host'] == chips):
                # Every chip of the host grades (one child process per chip): no engines on a Craftax farm.
                raise ValueError(f'craftax grading: a grading_only TPU farm with one slot per chip ({chips})')
            if 'janestreet' in families:
                # Both families own TPU chips (JS persistent workers, Craftax child processes): never on one host.
                # CPU families may share the host; pin Craftax compiles with CRAFTAX_CHIP_CPUS then.
                raise ValueError('craftax and janestreet grading cannot share a host')
        if 'zapbench' in families:
            spec = families['zapbench']
            if self.inference_only and not (self.grading_only and spec['slots_per_host'] == self.tpu_chips):
                # Every chip of the host grades (one child process per chip): no engines on a ZAPBench farm.
                raise ValueError(f'zapbench grading: a grading_only farm with one slot per chip ({self.tpu_chips})')
            if 'janestreet' in families or 'craftax' in families:
                # All three own TPU chips: never two of them on one host. CPU families may share the host; reserve
                # ZAPBench's cores with ZAPBENCH_CPUS (and keep the CPU families' boxes off them).
                raise ValueError('zapbench grading cannot share a host with janestreet or craftax grading')
        if 'kakeya' in families and not (families['kakeya']['slots_per_host'] <= 256 and families['kakeya']['cpus'] <= 4
                                         and families['kakeya']['memory_max_gib'] <= 16):
            raise ValueError('kakeya grading: at most 256 slots, 4 CPUs and 16 GiB per host')
        for key in ('max_infra_retries', 'queue_factor', 'max_requests', 'result_retention_seconds',
                    'long_poll_seconds', 'farm_refresh_seconds', 'stdout_limit_bytes'):
            if type(getattr(g, key)) is not int or getattr(g, key) < 1:
                raise ValueError(f'grading.{key} must be a positive integer')
        if type(g.poll_seconds) not in (int, float) or g.poll_seconds <= 0:
            raise ValueError('grading.poll_seconds must be positive')
        if type(g.math_max_timeout_s) is not int or g.math_max_timeout_s < 0:
            raise ValueError('grading.math_max_timeout_s must be a nonnegative integer')
        if type(g.farm_transport) is not bool or type(g.local_systemd) is not bool:
            raise ValueError('grading flags must be boolean')
        if g.farm_transport and (not self.borrows_inference or self.inference_only):
            raise ValueError('grading.farm_transport requires a borrowing trainer')
        if type(g.farm_only) is not bool or (g.farm_only and not g.farm_transport):
            raise ValueError('grading.farm_only requires grading.farm_transport')
        if self.job_ports and (self.hosts != 1 or self.ports.worker_max - self.ports.worker_min > 189):
            raise ValueError('job_ports needs a single-host farm whose Ray worker range fits a 200-port block')
        if g.isolation not in ('systemd', 'bwrap'):
            raise ValueError("grading.isolation must be 'systemd' or 'bwrap'")
        for key in ('memory_gib', 'service_memory_gib', 'drain_seconds', 'time_limit_lead_seconds'):
            if type(getattr(g, key)) is not int or getattr(g, key) < 0:
                raise ValueError(f'grading.{key} must be a non-negative integer')
        systemd = g.isolation == 'systemd'
        if families and g.local_systemd and systemd and not self.systemd_runtime:
            raise ValueError('systemd-limited grading requires systemd_runtime')
        if families and self.inference_only:
            v = self.inference
            if not v.require_lease or (systemd and not self.systemd_runtime) or v.routing != 'ingress':
                raise ValueError('farm grading requires a lease-fenced farm through ingress (systemd isolation: a systemd farm)')
            if self.grading_host_sized:
                if not g.service_memory_gib or not g.service_cpus:
                    raise ValueError('host-sized grading needs grading.service_cpus and grading.service_memory_gib')
            elif not g.memory_gib:
                # The pool admits by GiB, so the reserve must hold the largest program.
                needed = 64 + max(f['memory_max_gib'] for f in families.values())
                if self.cache.reserve_gib < needed:
                    raise ValueError(f'farm grading needs cache.reserve_gib >= {needed} for one program plus services')
        minimum = 24 if self.engines_per_host or not self.inference_only else 1
        if type(g.service_cpus) is not int or g.service_cpus < 0 or 0 < g.service_cpus < minimum:
            raise ValueError(f'grading.service_cpus must be 0 (default) or at least {minimum}')

    def with_ports(self, http=None, ray_base=None):
        """This profile with its HTTP port and/or Ray port block moved, so several farms can share a host.

        ``ray_base`` B: Ray listens on B..B+8 and its workers use B+10 on, over the profile's worker-range width.
        Ports are per host, so a moved profile must have one host."""
        if http is None and ray_base is None:
            return self
        if self.hosts != 1:
            raise ValueError('moved farm ports need a single-host profile')
        ports = asdict(self.ports)
        if http is not None:
            ports['inference'] = http
        if ray_base is not None:
            width = ports['worker_max'] - ports['worker_min']
            ports.update({name: ray_base + i for i, name in enumerate(RAY_PORTS)},
                         worker_min=ray_base + 10, worker_max=ray_base + 10 + width)
        raw = self.to_dict()
        raw['ports'] = ports
        return type(self).from_dict(raw)

    @property
    def grading_host_sized(self):
        return any(f['slots_per_host'] == 0 for f in self.grading_families.values())

    def for_host(self, cpus, memory_bytes, threads_per_core=1):
        """This profile with host-sized families resolved for one host (``cpus`` allowed, ``memory_bytes``).

        The pool is every allowed CPU but the service block and the job's memory but the service GiB; each
        host-sized family gets as many slots as that pool holds (families share it; admission is by count).
        A PHYSICAL_CORE_FAMILIES grade takes whole cores with idle siblings, so its slots count the physical cores
        not shared with a service CPU: cpus // threads_per_core - service_cpus (each service CPU on its own core,
        as core_pool.layout picks them; conservative otherwise). A family the host cannot hold once is left out."""
        if not self.grading_host_sized:
            return self
        g = self.grading
        pool_cpus, pool_gib = cpus - g.service_cpus, memory_bytes // 1024 ** 3 - g.service_memory_gib
        pool_cores = cpus // max(1, threads_per_core) - g.service_cpus
        families = {}
        for name, spec in self.grading_families.items():
            if spec['slots_per_host'] == 0:
                units = pool_cores if name in PHYSICAL_CORE_FAMILIES else pool_cpus
                spec = dict(spec, slots_per_host=min(units // spec['cpus'], pool_gib // spec['memory_gib']))
                if spec['slots_per_host'] < 1 or spec['memory_max_gib'] > pool_gib:
                    continue
            families[name] = spec
        if not families:
            raise RuntimeError(f'{pool_cpus} CPUs and {pool_gib} GiB hold no grade of any family')
        raw = self.to_dict()
        raw['grading'] = dict(raw['grading'], families=families, memory_gib=pool_gib)
        return type(self).from_dict(raw)

    @property
    def grading_pool(self):
        """Every grading family on this profile's hosts draws from one core pool."""
        return bool(self.grading_families or self.science_routing_evaluator == 'parallel-v2'
                    or self.science_placement_runtime == 'cpu300-4g-v1')

    @property
    def grading_service_cpus(self):
        if self.grading.service_cpus:
            return self.grading.service_cpus
        # A farm needs CPUs for its engines and ingress; a trainer host also
        # runs the trainer and client (the v4-64 placement layout left 48).
        return 24 + 12 * self.engines_per_host if self.inference_only else 48

    @property
    def grading_memory_gib(self):
        """GiB of the cache reserve available to grades (64 stay for services).

        A farm grades with its whole reserve. A trainer host keeps the grading
        memory its declared families always had (slots x reservation, e.g. the
        legacy 16 x 4 = 64 GiB math cap), so host-RAM offload keeps its headroom.
        """
        available = self.cache.reserve_gib - 64
        if self.grading.memory_gib:
            return self.grading.memory_gib
        if self.inference_only:
            return available
        caps = [f['slots_per_host'] * f['memory_gib'] for f in self.grading_families.values()]
        if self.science_routing_evaluator == 'parallel-v2':
            caps.append(self.science_routing_slots_per_host * 20)
        if self.science_placement_runtime == 'cpu300-4g-v1':
            caps.append(self.science_placement_slots_per_host * self.science_placement_memory_gib)
        # Families grade side by side on one host, so their caps add up.
        return max(1, min(available, sum(caps))) if caps else available

    def ray_service_cpus(self, rank):
        """Ray CPUs for this host's non-grading actors.

        Engines take 8 each (on a group's head host), a TrainerRank 8 and the
        ingress 1 (head only). Roles of train+infer ranks are chosen after the
        topology probe, so such a host budgets for the larger of the two.
        """
        ingress = 1 if rank == 0 else 0
        engines = 8 * self.engines_per_host if self.inference.hosts_per_engine == 1 else 8
        if self.inference_only:
            return engines + ingress
        if self.inference.remote_only:
            return 8 + ingress
        return max(8, engines) + ingress

    @property
    def ray_cpus_per_host(self):
        if self.ray_cpu_capacity:
            return self.ray_cpu_capacity
        # Leave scheduler capacity for controller/Serve actors as well as graders.
        if self.inference_only and self.grading_families:
            # Every engine on the host takes 8, plus ingress (1) and host/service
            # overhead (8), then the declared grading slots. A v6e-8 farm runs two
            # engines, so budgeting for one would starve its grading slots of CPU.
            return 8 * self.engines_per_host + 9 + sum(
                f['slots_per_host'] * f['cpus'] for f in self.grading_families.values())
        if self.science_routing_evaluator == 'parallel-v2':
            return 10 * self.science_routing_slots_per_host + 8
        if self.science_task == 'placement' and self.science_placement_backend == 'cpu':
            return max(32, self.science_placement_cpus_per_case * self.science_placement_slots_per_host + 8)
        return max(32, 4 * self.science_routing_slots_per_host + 8) if self.science_task == 'routing' else 32

    @property
    def is_recurrent_gemma(self):
        return self.client_env.get("TTD_ENV") in (
            "recurrent_gemma", "recurrentgemma", "pallas_rglru", "rg_lru")

    @property
    def requires_source_overlay(self):
        return (not self.inference_only or self.adapter_count > 1 or self.inference.require_lease or self.is_recurrent_gemma or self.training_smoke
                or bool(self.grading_families) or self.grading.farm_transport
                or self.has_problem_prompt_overlay or self.has_adaptive_pwc_overlay
                or self.has_answer_only_overlay or self.trainer.backward_warmup
                or self.inference.hosts_per_engine > 1
                or (self.inference.native_thinking_budget and not self.inference_only))

    @property
    def has_answer_only_overlay(self):
        return self.client_env.get("TTD_ANSWER_ONLY_CODE") == "1"

    @property
    def has_adaptive_pwc_overlay(self):
        return self.client_env.get("TTD_ADV_ESTIMATOR") == "piecewise_valid_entropic_centered_adaptive"

    @property
    def has_problem_prompt_overlay(self):
        env = self.client_env.get("TTD_ENV")
        return (env == "circle_packing" or
                env == "ac_inequalities" and self.client_env.get("TTD_PROBLEM_TYPE") == "ac2")

    @property
    def has_math_environment(self):
        env = self.client_env.get("TTD_ENV")
        return (env in ("erdos_min_overlap", "circle_packing") or env in CONSTRUCTION_ENVS or
                env == "ac_inequalities" and self.client_env.get("TTD_PROBLEM_TYPE") in ("ac1", "ac2"))

    @property
    def od_v4_64_subset(self):
        """A job on the on-demand v4-64 pool, which hands jobs workers 0-5 only (SKYPILOT_HOST_SUBSET; 6-7
        serve another application): an inference-only farm with one single-host engine per worker, or a
        remote-only trainer on four of the six (idle_ranks). Six hosts are never one cross-host slice.
        The pool is on-demand and not a queued resource."""
        return (self.accelerator == "tpu-v4-64" and self.hosts == 6
                and (self.inference_only or self.inference.remote_only))

    @property
    def od_v4_64_partition(self):
        """A trainer on workers the pool's SkyPilot job also runs on: never stop or reuse anything of that job."""
        return bool(self.assigned_host_ips) and self.accelerator == "tpu-v4-64"

    @property
    def partition_memory_max_gib(self):
        """Cap of the runtime unit (RAM cache, trainer, client, Ray). Grades run in units of their own, so what
        this job can take from the host is cache + reserve, and an excess dies here rather than in the pool's job."""
        return self.cache.trainer_gib + self.cache.reserve_gib - self.grading_memory_gib

    @property
    def idle_ranks(self):
        """Ranks of this job's Ray cluster without chips or grades: only the OD v4-64 trainer has any."""
        return OD_V4_64_IDLE_RANKS if self.od_v4_64_subset and not self.inference_only else ()

    @property
    def active_ranks(self):
        return [rank for rank in range(self.hosts) if rank not in self.idle_ranks]

    @property
    def native_thinking_format(self):
        return 'qwen3.5-27b' if self.model_preset == 'qwen3.8-27b' else self.model_preset

    @classmethod
    def from_dict(cls, raw):
        data = dict(raw)
        preset_name = data.get("model_preset", "qwen3.5-27b")
        if preset_name not in PRESETS:
            raise ValueError(f"unknown model_preset {preset_name!r}; known: {sorted(PRESETS)}")
        preset = PRESETS[preset_name]
        data.setdefault("model", preset.hf_model)
        data.setdefault("client_context_window", preset.client_context_window)
        data.setdefault("client_phase1_max_tokens", preset.client_phase1_max_tokens)
        data.setdefault("client_member_spec", preset.member_spec)
        data.setdefault("client_learning_rate", preset.learning_rate)
        trainer = dict(maxtext_model=preset.maxtext_model, maxtext_spec=preset.maxtext_spec)
        trainer.update(preset.trainer)
        trainer.update(data.get("trainer") or {})
        data["trainer"] = trainer
        inference = dict(preset.inference)
        inference.update(data.get("inference") or {})
        data["inference"] = inference
        for key, kind in (("ports", Ports), ("cache", Cache), ("trainer", Trainer),
                          ("inference", Inference), ("grading", Grading)):
            data[key] = kind(**(data.get(key) or {}))
        if "$" in data.get("root", ""):
            import os
            data["root"] = os.path.expandvars(data["root"])  # e.g. one root per node on a shared filesystem
        config = cls(**data)
        config.validate()
        return config

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        raw = asdict(self)
        # The default runtime serializes as before the field existed: bootstrap contract hashes and older
        # readers of a serialized profile must not see a new key.
        if raw["inference"].get("serving_runtime") == "v0.23":
            del raw["inference"]["serving_runtime"]
        if raw["inference"].get("external_pool_admission_lease") is True:
            del raw["inference"]["external_pool_admission_lease"]  # likewise: absent unless turned off
        # Same rule for serve_trainer_only: absent unless set, so existing runs' seed-bootstrap contract fingerprint
        # (seed_bootstrap.py) and engine_version (serving.py) do not change.
        if not raw.get("serve_trainer_only"):
            raw.pop("serve_trainer_only", None)
        # Same rule for inference.cancel_inflight_on_commit (engine_version / contract hashes of existing runs).
        if not raw["inference"].get("cancel_inflight_on_commit"):
            raw["inference"].pop("cancel_inflight_on_commit", None)
        # Same rule for the region guard / writeback cap fields: absent while at their defaults.
        for key, default in (("bucket_locations", {}), ("region_seeded", []), ("writeback_cap_per_hour", 2000)):
            if raw.get(key) == default:
                raw.pop(key, None)
        return raw

    def region_uris(self):
        """Every gs:// path this job reads or writes: the whole profile (bucket, base bundle, caches, client_env,
        grading settings...), the run's writeback prefix, the uv archive bootstrap may fetch, and the Jane Street
        data a JS grading host stages unless the launch seeds it from a region copy."""
        from . import region_guard
        uris = list(region_guard.storage_uris(self.to_dict()))
        uris.append(self.run_gcs)
        uris.append(region_guard.uv_archive(self.bucket))
        if "janestreet" in (self.grading.families or {}) and "janestreet" not in self.region_seeded:
            uris.append(region_guard.JANESTREET_BUCKET)
        return uris

    def _validate_regions(self):
        """No gs:// path outside the job's region (region_guard.py). The region is the profile zone's; on the host
        bootstrap also checks it against GCE metadata before anything is downloaded."""
        from . import region_guard
        if not isinstance(self.bucket_locations, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in self.bucket_locations.items()):
            raise ValueError("bucket_locations must map bucket names to GCS location strings")
        if not isinstance(self.region_seeded, list) or not set(self.region_seeded) <= {"janestreet"}:
            raise ValueError("region_seeded may only list 'janestreet'")
        if type(self.writeback_cap_per_hour) is not int or not 1 <= self.writeback_cap_per_hour <= 100000:
            raise ValueError("writeback_cap_per_hour must be an integer in [1, 100000]")
        if self.accelerator == "cpu":
            # della CPU grading hosts are off GCP: none of their reads is a GCP cross-region transfer (every one is
            # internet egress, whatever the bucket), so there is no host region to hold them to.
            return
        region = region_guard.zone_region(self.effective_zone)
        region_guard.check(self.region_uris(), region, self.bucket_locations, what=f"{self.accelerator} job")

    def _validate_single_bucket(self):
        """Every storage path stays in `bucket`, and `bucket` is in the job's region.

        Cross-region reads are billed as egress and multiply with every spot
        recovery, which re-downloads the caches on a fresh VM. The bucket's
        region is read from the sk7524-tinker-tpu-<region> naming convention;
        a bucket whose region cannot be proven is rejected.
        """
        bucket = self.bucket.rstrip("/")
        match = re.fullmatch(r"gs://sk7524-tinker-tpu-([a-z]+-[a-z]+[0-9]+)", bucket)
        if not match:
            raise ValueError(f"single_bucket: cannot prove the region of {self.bucket}")
        region, zone = match.group(1), self.effective_zone
        if not zone.startswith(region + "-"):
            raise ValueError(f"single_bucket: bucket region {region} does not match zone {zone}")
        c = self.cache
        paths = {"base_bundle": self.base_bundle, "cache.hf": c.hf, "cache.orbax": c.orbax,
                 "cache.trainer_compile": c.trainer_compile, "cache.inference_compile": c.inference_compile,
                 "cache.trainer_compile_seed": c.trainer_compile_seed,
                 "cache.inference_compile_seed": c.inference_compile_seed}
        for name, path in paths.items():
            if path and path != bucket and not path.startswith(bucket + "/"):
                raise ValueError(f"single_bucket: {name} {path} is outside {bucket}")

    def _validate_remote_only(self):
        """All hosts train; every completion comes from leased farms.

        The controller waits without a deadline for a farm, so every layer that
        could abandon a queued request must be disabled by the launcher rather
        than by profile overrides (commands.py sets the watchdog/progress knobs).
        """
        v = self.inference
        if self.inference_only:
            raise ValueError('remote_only is a trainer setting, not an inference-only farm setting')
        if not v.external_pool_updates or v.external_pool_lease_scope != 'run' or not v.external_pool_require_initial:
            raise ValueError('remote_only requires run-scoped, supervisor-updated borrowing with a required initial reservation')
        if not v.external_pool_scheduler or not v.external_pool_attestation:
            raise ValueError('remote_only requires the hybrid scheduler and farm attestation')
        if self.trainer.hosts != len(self.active_ranks):
            raise ValueError('remote_only trains on every host of the slice')
        # v4-32 and v5p-32 are both four hosts of 2x2 chips stacked along z
        # (2x2x4), so the same 1,1,4 process grid and z-row ordering apply.
        # v6e-8 is one host of 2x4 chips: a single 1,1,1 process owns all eight.
        # The on-demand v4-64 hands out six hosts, four of which form a 2x4x2 box.
        if not self.assigned_host_ips and (self.accelerator, self.hosts) not in (('tpu-v4-32', 4), ('tpu-v5p-32', 4), ('tpu-v6e-8', 1), ('tpu-v4-64', 6)):
            raise ValueError('remote_only is validated for v4-32, v5p-32 (2x2x4), single-host v6e-8 and the 2x4x2 box of the on-demand v4-64 only')
        if self.od_v4_64_subset and (self.trainer.process_bounds, self.trainer.chip_bounds) != ('1,2,2', '2,2,1'):
            raise ValueError('an on-demand v4-64 trainer is the 2x4x2 box (process_bounds 1,2,2, chip_bounds 2,2,1)')
        if self.trainer.tp * self.trainer.fsdp != self.trainer.hosts * self.chips_per_host:
            raise ValueError('remote_only requires TP x FSDP over every chip of the slice')
        if self.accelerator == 'tpu-v6e-8' and (self.trainer.process_bounds, self.trainer.chip_bounds) != ('1,1,1', '2,4,1'):
            raise ValueError('a v6e-8 trainer is one process over the 2x4 chips (process_bounds 1,1,1, chip_bounds 2,4,1)')
        if ((self.bootstrap_layers or self.bootstrap_max_drafts or self.bootstrap_only)
                and (self.bootstrap_layers != 1 or self.bootstrap_all_hosts or self.bootstrap_only
                     or not self.bootstrap_max_drafts)):
            # No local engines exist to deploy and retire: only a bounded
            # single-layer bootstrap sampled through the leased farms.
            raise ValueError('remote_only bootstraps only a bounded single layer through its farms')
        if self.arena_grader_rank is not None or self.placement_ranks or self.frozen_benchmark or self.arena_samples:
            raise ValueError('remote_only excludes arena, placement and frozen-benchmark roles')
        if v.request_timeout < 86400:
            raise ValueError('remote_only requests queue for farms; inference.request_timeout must be at least 86400')
        for key in ('SKYRL_EXTERNAL_WATCHDOG_INFLIGHT_SEC', 'SKYRL_EXTERNAL_WATCHDOG_ABANDON_SEC',
                    'SKYRL_EXTERNAL_WATCHDOG_MAX_REDISPATCH'):
            if self.trainer_env.get(key, '0') != '0':
                raise ValueError(f'remote_only disables the external watchdog; do not set {key} in trainer_env')
        if 'TTD_SAMPLING_PROGRESS_TIMEOUT' in self.client_env:
            raise ValueError('remote_only disables the sampling progress timeout; do not set TTD_SAMPLING_PROGRESS_TIMEOUT')

    def _validate_od_v4_64_partition(self):
        """Everything here protects the pool job sharing workers 0,1 (see OD_V4_64_PARTITION_IPS)."""
        t = self.trainer
        if tuple(self.assigned_host_ips) != OD_V4_64_PARTITION_IPS or (t.process_bounds, t.chip_bounds) != ("1,2,1", "2,2,1"):
            raise ValueError("the on-demand v4-64 partition is workers 0,1 in order with bounds 1,2,1 and chips 2,2,1")
        if self.science_task or self.inference.hosts_per_engine != 1 or not self.systemd_runtime:
            raise ValueError("the on-demand v4-64 partition is a systemd math or plain remote-only trainer")
        if self.storage_min_free_gib or self.checkpoint_cleanup_timeout:
            # Reclaiming decides from what a pool worker can assume: it must never touch the shared home.
            raise ValueError("the on-demand v4-64 partition runs no storage cleanup (storage_min_free_gib and checkpoint_cleanup_timeout 0)")
        def bound(ports, systemd):
            values = asdict(ports)
            low, high = values.pop("worker_min"), values.pop("worker_max")
            return {*values.values(), systemd, *range(low, high + 1)}
        if bound(self.ports, self.systemd_port) & bound(Ports(), Config.systemd_port):
            raise ValueError("the on-demand v4-64 partition must use ports apart from the pool job's defaults")
        if Path(self.root).name != self.run_id:
            raise ValueError("the on-demand v4-64 partition needs its own root, ~/.cache/<run_id>")
        if self.partition_memory_max_gib < self.cache.trainer_gib:
            raise ValueError("the on-demand v4-64 partition leaves its runtime no memory beyond the RAM cache")

    def validate(self):
        if type(self.inference.external_pool_requests_per_engine) is not int or self.inference.external_pool_requests_per_engine < 0:
            raise ValueError('external_pool_requests_per_engine must be a nonnegative integer')
        from urllib.parse import urlsplit
        if type(self.ray_cpu_capacity) is not int or self.ray_cpu_capacity < 0:
            raise ValueError('ray_cpu_capacity must be a nonnegative integer')
        if type(self.inference.external_pool_updates) is not bool:
            raise ValueError('external_pool_updates must be boolean')
        if type(self.inference.cancel_inflight_on_commit) is not bool:
            raise ValueError('cancel_inflight_on_commit must be boolean')
        if (self.inference.cancel_inflight_on_commit and self.borrows_inference and not self.inference.remote_only
                and self.inference.external_pool_target_leases <= 1):
            # The single-lease Borrower fences (loses) its lease on a cancelled request; only the multi-farm
            # borrower ('probe' policy) keeps its leases across a commit cancel.
            raise ValueError('cancel_inflight_on_commit with borrowed inference needs the multi-farm borrower '
                             '(remote_only or external_pool_target_leases > 1)')
        pool = self.inference.external_pool_urls
        if not isinstance(pool, dict):
            raise ValueError('external_pool_urls must map exact model IDs to URL lists')
        candidate_limit = self.inference.external_pool_candidate_limit
        if type(candidate_limit) is not int or not 1 <= candidate_limit <= 64:
            raise ValueError('external_pool_candidate_limit must be an integer in [1,64]')
        for model, urls in pool.items():
            if not isinstance(model, str) or not model or not isinstance(urls, list):
                raise ValueError('external_pool_urls must map exact model IDs to URL lists')
            if any(not isinstance(value, str) for value in urls):
                raise ValueError('external service URL must be a string')
            if len(urls) > candidate_limit or len(set(urls)) != len(urls):
                raise ValueError(f'at most {candidate_limit} distinct external service URLs per model')
            for value in urls:
                if not isinstance(value, str):
                    raise ValueError('external service URL must be a string')
                url = urlsplit(value)
                if (url.scheme not in ('http', 'https') or not url.hostname or url.username
                        or url.password or url.query or url.fragment or url.path not in ('', '/')
                        or value.endswith('/')):
                    raise ValueError('external service URL must be an HTTP(S) origin without credentials or trailing slash')
                try:
                    url.port
                except ValueError as exc:
                    raise ValueError('invalid external service port') from exc
        for name in ('engines', 'max_n', 'max_concurrent_requests', 'rpc_timeout', 'prepare_timeout', 'release_timeout',
                     'lease_seconds', 'heartbeat_seconds', 'health_grace_seconds', 'initial_wait_seconds',
                     'target_leases', 'queue_alert_seconds'):
            value = getattr(self.inference, 'external_pool_' + name)
            if type(value) is not int or value <= 0:
                raise ValueError('external pool limits must be positive integers')
        if self.inference.external_pool_target_leases > candidate_limit:
            raise ValueError('external_pool_target_leases cannot exceed external_pool_candidate_limit')
        if (self.inference.external_pool_target_leases > 1 and self.borrows_inference
                and (self.inference.external_pool_lease_scope != 'run'
                     or not self.inference.external_pool_scheduler
                     or not self.inference.external_pool_attestation)):
            raise ValueError('multiple farms require run-scoped borrowing, the hybrid scheduler and attestation')
        accepted = self.inference.external_pool_required_compatibility
        if (not isinstance(accepted, list) or len(set(accepted)) != len(accepted)
                or any(not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in accepted)):
            raise ValueError('external_pool_required_compatibility must list distinct sha256 hex digests')
        if (type(self.inference.farm_cancel_grace_seconds) is not int or self.inference.farm_cancel_grace_seconds <= 0
                or self.inference.farm_cancel_grace_seconds >= self.inference.farm_drain_timeout):
            raise ValueError('farm_cancel_grace_seconds must be a positive integer below farm_drain_timeout')
        if type(self.inference.remote_only) is not bool:
            raise ValueError('remote_only must be boolean')
        if type(self.inference.external_pool_dynamic_engines) is not bool:
            raise ValueError('external_pool_dynamic_engines must be boolean')
        if self.inference.external_pool_dynamic_engines and not self.inference.external_pool_attestation:
            raise ValueError('dynamic farm engine counts require attestation')
        if self.inference.remote_only:
            self._validate_remote_only()
        self._validate_grading()
        if (self.inference.external_pool_lease_seconds <=
                3 * max(self.inference.external_pool_heartbeat_seconds, self.inference.external_pool_rpc_timeout)):
            raise ValueError('external lease must allow at least three heartbeat/RPC intervals')
        if not 30 <= self.inference.external_pool_lease_seconds <= 86400:
            raise ValueError('external lease TTL must satisfy the farm API range of 30..86400 seconds')
        if self.inference.external_pool_lease_scope not in ('phase', 'run'):
            raise ValueError('external lease scope must be phase or run')
        if type(self.inference.farm_drain_timeout) is not int or self.inference.farm_drain_timeout <= 0:
            raise ValueError('farm drain timeout must be a positive integer')
        if self.inference.external_pool_lease_scope == 'run' and not self.borrows_inference:
            raise ValueError('run reservations require inference borrowing')
        if self.inference.external_pool_require_initial and self.inference.external_pool_lease_scope != 'run':
            raise ValueError('initial reservation admission requires run scope')
        if self.inference.external_pool_scheduler and not self.borrows_inference:
            raise ValueError('hybrid scheduling requires inference borrowing')
        if self.borrows_inference:
            if (self.inference.routing != 'ingress' or self.adapter_count != 1 or self.inference_only
                    or self.arena_models or self.arena_samples or not self.inference.native_thinking_budget):
                raise ValueError('inference borrowing requires single-model native training through ingress')
            if (self.client_env.get('TTD_LEAGUE_PIPELINE', '1') != '1'
                    or self.client_env.get('TTD_DISTILL_ENABLED', '0') != '0'):
                raise ValueError('inference borrowing requires the pipelined sampling phase without distillation')
        placement_suite = self.client_env.get('SCIENCE_PLACEMENT_SUITE', 'ibm17-proxy-v1')
        # Names only: this module also loads in the hosts' bare system Python (no numpy), so it must not import
        # tpu.science.challenge_contract. Keep in step with challenge_contract.SUITES (test_placement_search_suite).
        placement_suites = ('ibm17-proxy-v1', 'ibm8-proxy-v1')
        if placement_suite not in placement_suites:  # full IBM17, or a declared search suite (ibm8-proxy-v1)
            raise ValueError(f'unknown SCIENCE_PLACEMENT_SUITE {placement_suite!r}; expected one of {sorted(placement_suites)}')
        if placement_suite != 'ibm17-proxy-v1' and self.science_placement_backend != 'cpu':
            raise ValueError('a placement search suite requires the CPU placement backend')
        if self.science_placement_backend not in ('cpu', 'tpu'):
            raise ValueError('placement backend must be cpu or tpu')
        placement_slots = self.science_placement_slots_per_host
        if self.science_placement_runtime not in ('legacy', 'cpu300-4g-v1'):
            raise ValueError('unknown placement runtime')
        modern = self.science_placement_runtime == 'cpu300-4g-v1'
        if modern and (self.science_task != 'placement' or self.science_placement_backend != 'cpu' or not self.systemd_runtime):
            raise ValueError('five-minute placement requires CPU placement and systemd')
        if modern:
            from tpu.science.placement_resources import contract
            contract(placement_slots, cpus=self.science_placement_cpus_per_case, memory_gib=self.science_placement_memory_gib)
        elif (self.science_placement_cpus_per_case, self.science_placement_memory_gib) != (4, 4):
            raise ValueError('custom placement resources require modern CPU runtime')
        if modern and self.cache.reserve_gib < self.science_placement_memory_gib * placement_slots + 64:
            raise ValueError('expanded grading requires per-case memory per slot plus 64 GiB runtime reserve')
        if self.client_env.get('SCIENCE_PLACEMENT_RUNTIME', self.science_placement_runtime) != self.science_placement_runtime:
            raise ValueError('conflicting placement runtime override')
        if type(placement_slots) is not int or not 1 <= placement_slots <= (192 // self.science_placement_cpus_per_case if modern else 16):
            raise ValueError('placement CPU slot count exceeds runtime contract')
        if self.science_placement_backend == 'cpu':
            if self.science_task != 'placement':
                raise ValueError('CPU placement backend requires science placement')
            if max(self.cache.trainer_gib, self.cache.inference_gib) > 128:
                raise ValueError('CPU placement requires RAM caches capped at 128 GiB')
        elif placement_slots != 2:
            raise ValueError('placement CPU slots require the CPU backend')
        helper = self.client_env.get('SCIENCE_PLACEMENT_HELPER', 'none')
        if helper not in ('none', 'fast_proxy_v1') or (helper != 'none' and (
                self.science_task != 'placement' or self.science_placement_backend != 'cpu')):
            raise ValueError('fast proxy requires CPU science placement')
        routing_suite = self.client_env.get('SCIENCE_ROUTING_SUITE', 'full')
        if routing_suite not in ('full', 'q20') or (routing_suite != 'full' and self.science_task != 'routing'):
            raise ValueError('SCIENCE_ROUTING_SUITE must be full or q20 for science routing')
        slots = self.science_routing_slots_per_host
        if self.science_routing_evaluator not in ('serial-v1', 'parallel-v2', 'parallel-v3'):
            raise ValueError('unknown routing evaluator')
        if self.science_routing_evaluator == 'parallel-v3':
            from tpu.science.routing_resources import CASE_OUTER_SECONDS
            # Per-case requests exist only in the grading transport; the trainer host holds no routing box.
            if (self.science_task != 'routing' or routing_suite != 'full' or not self.grading.farm_only
                    or 'routing' not in self.grading_families):
                raise ValueError('parallel-v3 routing requires the full suite and a farm_only routing grading family')
            if int(self.client_env.get('EVAL_TIMEOUT', '0')) < 2 * CASE_OUTER_SECONDS + 30:
                raise ValueError('parallel-v3 routing needs queue allowance plus the per-case outer runtime')
            if self.client_env.get('SCIENCE_ROUTING_EVALUATOR', 'parallel-v3') != 'parallel-v3':
                raise ValueError('routing evaluator override conflicts with profile')
        if self.science_routing_evaluator == 'parallel-v2':
            if self.science_task != 'routing' or routing_suite != 'full' or not self.systemd_runtime:
                raise ValueError('parallel routing requires full suite and systemd runtime')
            if type(slots) is not int or not 1 <= slots <= 10:
                raise ValueError('parallel routing supports at most ten programs per host')
            if self.cache.reserve_gib < slots * 20 + 64:
                raise ValueError('parallel routing cache reserve must cover grading plus 64 GiB for services')
            if int(self.client_env.get('EVAL_TIMEOUT', '0')) < 4200:
                raise ValueError('parallel routing needs queue allowance plus 2100-second outer runtime')
            if self.client_env.get('SCIENCE_ROUTING_EVALUATOR', 'parallel-v2') != 'parallel-v2':
                raise ValueError('routing evaluator override conflicts with profile')
        if type(slots) is not int or not 1 <= slots <= 16:
            raise ValueError('routing grading slots must be an integer in [1,16] (128 GiB maximum)')
        if slots != 2 and self.science_task != 'routing':
            raise ValueError('routing grading slots only apply to science routing')
        if slots > 2 and max(self.cache.trainer_gib, self.cache.inference_gib) > 128:
            raise ValueError('expanded routing grading requires RAM caches capped at 128 GiB')
        if type(self.bootstrap_only) is not bool:
            raise ValueError('bootstrap_only must be a boolean')
        if self.bootstrap_reuse_contract_sha256 or self.bootstrap_reuse_pool_sha256:
            if (not all(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value)
                        for value in (self.bootstrap_reuse_contract_sha256, self.bootstrap_reuse_pool_sha256))
                    or not self.bootstrap_layers or not self.checkpoint_resume or self.bootstrap_only):
                raise ValueError('bootstrap reuse requires both SHA256 pins, bootstrap layers, and checkpoint resume')
        if self.bootstrap_reuse_source_run_id:
            if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}', self.bootstrap_reuse_source_run_id)
                    or self.bootstrap_reuse_source_run_id == self.run_id
                    or not self.bootstrap_reuse_contract_sha256):
                raise ValueError('shared bootstrap requires a distinct source and pinned pool')
        if self.seed_pool_sha256 and (not re.fullmatch(r'[0-9a-f]{64}', self.seed_pool_sha256)
                or not self.science_task or self.inference_only or self.bootstrap_layers):
            raise ValueError('imported seed checksum requires science training without local bootstrap')
        if type(self.bootstrap_layers) is not int or self.bootstrap_layers not in (0, 1, 2):
            raise ValueError('bootstrap_layers must be 0, 1, or 2')
        if self.bootstrap_all_hosts and not self.bootstrap_layers:
            raise ValueError('bootstrap_all_hosts requires bootstrap_layers')
        if self.bootstrap_only:
            routing_seeds = (self.science_task == 'routing' and self.accelerator == 'tpu-v4-32'
                             and self.inference_only and self.trainer.hosts == 0)
            circuit_seeds = (self.science_task == 'placement' and self.accelerator == 'tpu-v4-64'
                             and not self.inference_only and self.trainer.hosts == 4
                             and self.science_placement_backend == 'cpu'
                             and self.client_env.get('SCIENCE_PLACEMENT_HELPER') == 'fast_proxy_v1'
                             and self.bootstrap_layers == 1 and self.bootstrap_all_hosts)
            bounded_seeds = (self.accelerator == 'tpu-v4-64' and self.hosts == 8
                             and self.trainer.hosts == 4 and not self.inference_only
                             and self.bootstrap_max_drafts > 0 and self.bootstrap_all_hosts
                             and (self.science_task == 'routing' or
                                  (self.science_task == 'placement' and self.science_placement_backend == 'cpu')))
            if (not self.bootstrap_layers or not (routing_seeds or circuit_seeds or bounded_seeds)
                    or self.inference_only_ranks is not None or self.frozen_benchmark
                    or self.arena_samples or self.arena_service_only):
                raise ValueError('bootstrap-only requires v4-32 routing seeds or all-host v4-64 CPU science drafts')
        if any(type(value) is not bool for value in (self.bootstrap_fixed_budget, self.bootstrap_require_full_pool)):
            raise ValueError('bootstrap fixed budget and full pool flags must be boolean')
        if self.bootstrap_seed is not None and (type(self.bootstrap_seed) is not int or not 0 <= self.bootstrap_seed < 2**31):
            raise ValueError('bootstrap_seed must be a nonnegative 31-bit integer')
        if (self.bootstrap_fixed_budget or self.bootstrap_require_full_pool or self.bootstrap_seed is not None) and not self.bootstrap_max_drafts:
            raise ValueError('bootstrap sampling options require a bounded bootstrap')
        if self.bootstrap_max_drafts:
            if (type(self.bootstrap_max_drafts) is not int or self.bootstrap_max_drafts < 1
                    or type(self.bootstrap_target_valid) is not int or not 1 <= self.bootstrap_target_valid <= min(1000, self.bootstrap_max_drafts)
                    or type(self.bootstrap_group_size) is not int or not 1 <= self.bootstrap_group_size <= 32
                    or type(self.bootstrap_max_groups) is not int or not 1 <= self.bootstrap_max_groups <= 64
                    or self.bootstrap_max_drafts % self.bootstrap_group_size):
                raise ValueError('invalid bounded bootstrap budgets')
            bootstrap_shape = ((self.accelerator == 'tpu-v4-64' and self.hosts == 8 and self.trainer.hosts == 4)
                               or (self.accelerator == 'tpu-v6e-32' and self.hosts == 8 and self.trainer.hosts == 4)
                               or (self.accelerator == 'tpu-v5p-32' and self.hosts == 4 and self.trainer.hosts == 1)
                               or (self.accelerator == 'tpu-v5p-64' and self.hosts == 8 and self.trainer.hosts == 1
                                   and self.science_task == 'placement' and self.science_placement_backend == 'cpu')
                               or (self.inference.remote_only and self.trainer.hosts == self.hosts))
            remote = self.inference.remote_only
            if (not bootstrap_shape
                    or self.bootstrap_layers != 1 or self.bootstrap_all_hosts == remote
                    or self.inference_only or self.adapter_count != 1 or self.seed_pool_sha256
                    or not (self.science_task or self.has_math_environment or self.is_recurrent_gemma)
                    or (self.is_recurrent_gemma != (self.arena_grader_rank is not None))
                    or (not remote and (self.inference.hosts_per_engine != 1 or self.inference.tp != 4))
                    or not self.inference.native_thinking_budget or self.inference.routing != 'ingress'
                    or self.client_env.get('TTD_MIN_VALID_PER_GROUP', '0') != '0'):
                raise ValueError('bounded bootstrap requires native v4-64/v5p-32/v6e-32 math, CPU science, or dedicated-grader RG training')
        elif self.bootstrap_layers and (not self.science_task
                or (self.inference_only and not self.bootstrap_only)
                or self.adapter_count != 1 or (self.accelerator not in ('tpu-v4-64', 'tpu-v6e-32') and not self.bootstrap_only)
                or self.inference.hosts_per_engine != 1 or self.inference.tp != 4
                or not self.inference.native_thinking_budget or self.inference.routing != 'ingress'
                or self.client_env.get('TTD_MIN_VALID_PER_GROUP', '0') != '0'):
            raise ValueError('bootstrap requires single-model v4-64/v6e-32 science training or v4-32 routing seeds with native TP4 ingress')
        if self.has_answer_only_overlay:
            if not (self.has_math_environment or self.is_recurrent_gemma or self.science_task):
                raise ValueError("answer-only extraction requires a supported math, RG-LRU or science environment")
            if self.client_env.get("TTD_ANSWER_MODEL_FAMILY") not in ("qwen", "gemma", "muse"):
                raise ValueError("answer-only extraction requires an explicit model family")
        if self.has_adaptive_pwc_overlay and not (self.has_math_environment or self.is_recurrent_gemma
                # AHC results carry correctness 0/1 and an invalid reward of exactly 0, as the adaptive estimator needs.
                or self.science_task == 'ahc'
                or (self.science_task == 'routing' and (routing_suite == 'q20'
                    or routing_suite == 'full' and self.science_routing_evaluator in ('parallel-v2', 'parallel-v3')))
                or (self.science_task == 'placement' and self.science_placement_backend == 'cpu'
                    and self.client_env.get('SCIENCE_PLACEMENT_HELPER') == 'fast_proxy_v1')):
            raise ValueError("adaptive PWC is enabled only for Erdos, AC1/AC2, circle packing, RG-LRU, AHC, Q20 or parallel-v2/v3 full-suite qubit, or helper-enabled CPU circuit")
        if self.training_smoke and (self.inference_only or self.adapter_count != 1 or self.client_env.get('NUM_EPOCHS') != '1'):
            raise ValueError('training smoke requires one adapter and exactly one training step')
        if self.arena_grader_rank is not None:
            grader_shape = ((self.accelerator == 'tpu-v5p-32' and self.hosts == 4 and self.trainer.hosts == 1)
                            or (self.accelerator in ('tpu-v4-64','tpu-v6e-32') and self.hosts == 8 and self.trainer.hosts == 4))
            if (type(self.arena_grader_rank) is not int or self.arena_grader_rank != 1
                    or not grader_shape or not self.is_recurrent_gemma
                    or self.inference_only or self.inference_only_ranks is not None
                    or self.arena_samples or self.arena_service_only or self.frozen_benchmark):
                raise ValueError("Dedicated RG grader requires v5p-32, v4-64 or v6e-32 training with reserved grader rank 1")
            if self.client_env.get("ARENA_QUEUE_URL"):
                raise ValueError("Dedicated RG grader uses workload Ray tasks; remove ARENA_QUEUE_URL")
        if self.arena_service_only and (not self.inference_only or not self.arena_samples):
            raise ValueError('arena service requires an inference-only judge profile')
        if type(self.arena_samples) is not int or not 0 <= self.arena_samples <= 256:
            raise ValueError("arena_samples must be an integer between 0 and 256")
        if type(self.arena_replicas_per_model) is not int or self.arena_replicas_per_model not in (1, 2):
            raise ValueError("arena_replicas_per_model must be 1 or 2")
        arena_ranks = list(range(1, 3 * self.arena_replicas_per_model + 1))
        if self.arena_samples and (not self.inference_only or self.trainer.hosts != 0
                or self.inference_only_ranks != arena_ranks or self.hosts not in (4, 8)
                or max(arena_ranks) >= self.hosts):
            raise ValueError("Arena sampling requires one judge host and three equally replicated models")
        if self.arena_models:
            if not self.arena_samples or len(self.arena_models) != 3:
                raise ValueError("arena_models requires three models and arena sampling")
            names = [entry.get("model_preset") for entry in self.arena_models]
            if len(set(names)) != 3 or any(n not in PRESETS for n in names):
                raise ValueError("arena_models requires three distinct known presets")
            for rank in self.inference_only_ranks:
                child = self.for_inference_rank(rank)
                if child.inference.hosts_per_engine != 1 or child.inference.tp != 4:
                    raise ValueError("arena_models requires a single-host TP4 engine per model")
                if self.arena_concurrency > child.inference.max_sequences:
                    raise ValueError("arena concurrency exceeds engine capacity")
        if (type(self.arena_concurrency) is not int or self.arena_concurrency < 1
                or type(self.arena_max_tokens) is not int or self.arena_max_tokens < 1):
            raise ValueError("arena concurrency and token limit must be positive integers")
        if self.inference.serving_runtime not in SERVING_RUNTIMES:
            raise ValueError(f"serving_runtime must be one of {sorted(SERVING_RUNTIMES)}")
        if (self.inference.serving_runtime != "v0.23" and self.inference.max_loras != 1
                and not (self.inference.require_lease or self.inference.remote_only)):
            # Several resident adapters on v0.32 only where one lease owns them all: a lease farm (multi-adapter
            # lease, serving.py) or the remote-only ingress that leases such farms (MOMO model-level ingress).
            raise ValueError("serving_runtime v0.32 is validated with one LoRA slot")
        if type(self.inference.native_thinking_budget) is not bool:
            raise ValueError("native_thinking_budget must be a boolean")
        if self.inference.native_thinking_budget:
            if self.model_preset not in ("qwen3.5-27b", "qwen3.8-27b", "gemma4-31b", "muse-glimmer-30b"):
                raise ValueError("unsupported native thinking model")
            if not self.inference_only and (self.adapter_count != 1 or self.client_env.get("TTD_MIN_THINK_TOKENS", "0") != "0"):
                raise ValueError("native training currently requires one adapter and min_think_tokens=0")
        if self.arena_thinking_tokens is not None:
            if (type(self.arena_thinking_tokens) is not int or self.arena_thinking_tokens < 0
                    or self.arena_thinking_tokens + 128 >= self.arena_max_tokens):
                raise ValueError("thinking cap must reserve transition and answer tokens")
            if not self.arena_samples or not self.inference.native_thinking_budget:
                raise ValueError("arena thinking cap requires native thinking budget serving")
        import math
        if type(self.adapter_count) is not int or self.adapter_count < 1:
            raise ValueError("adapter_count must be a positive integer")
        if (type(self.pooled_group_size) is not int or self.pooled_group_size < self.adapter_count
                or self.pooled_group_size % self.adapter_count):
            raise ValueError("pooled_group_size must be divisible by adapter_count")
        if not math.isfinite(self.importance_cap) or self.importance_cap < 1:
            raise ValueError("importance_cap must be finite and >= 1")
        if self.inference.max_loras < self.adapter_count:
            raise ValueError("inference max_loras must cover every sampling adapter")
        if self.trainer.stacked_lora_training and self.adapter_count < 2:
            raise ValueError("stacked training requires multiple adapters")
        if self.trainer.stacked_lora_verify and not self.trainer.stacked_lora_training:
            raise ValueError("stacked replay verification requires stacked training")
        if self.stacked_probe and (not self.trainer.stacked_lora_verify or self.adapter_count != 2):
            raise ValueError("short stacked probe requires two adapters and replay verification")
        if self.attention_replay and (self.adapter_count != 1 or self.inference_only
                                      or self.stacked_probe or self.is_recurrent_gemma
                                      or self.model_preset not in ("gemma4-31b", "qwen3.5-27b", "muse-glimmer-30b")):
            raise ValueError("attention replay requires one Gemma, Qwen or Muse adapter and a training executor")
        if self.attention_replay and (Path(self.attention_replay_fixture).name != self.attention_replay_fixture
                                      or not self.attention_replay_fixture.endswith('.json')):
            raise ValueError("attention replay fixture must be a local JSON filename")
        if self.adapter_count > 1:
            if self.model not in ("Qwen/Qwen3.5-27B", "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
                raise ValueError("pooled multi-LoRA supports Qwen3.5 and GPT-OSS")
            if not self.inference_only and (self.trainer.minimal_fb_output
                                           or self.trainer_env.get("TUNIX_MINIMAL_FB_OUTPUT", "0") != "0"):
                raise ValueError("pooled multi-LoRA requires full backward logprobs; set trainer.minimal_fb_output=false")
            if self.inference.routing != "ingress":
                raise ValueError("pooled multi-LoRA requires ingress routing for adapter publication")
            if self.trainer_env.get("TUNIX_LORA_MIX_GAMMA", "").strip():
                raise ValueError("pooled multi-LoRA cannot be combined with the carried/fresh LoRA mix")
            fields = self.client_member_spec.split(":")
            if len(fields) != 3 or fields[0] != self.model:
                raise ValueError("pooled multi-LoRA requires one model:renderer:tag member spec")
        if self.inference_only_ranks is not None:
            ranks = self.inference_only_ranks
            if (not self.inference_only or not isinstance(ranks, list) or not ranks
                    or any(type(r) is not int or not 0 <= r < self.hosts for r in ranks)
                    or len(set(ranks)) != len(ranks)):
                raise ValueError("inference_only_ranks requires unique valid ranks in inference-only mode")
        placement_ranks = self.placement_ranks
        if self.science_task:
            science_shape = ((self.accelerator in ("tpu-v6e-32", "tpu-v4-64") and self.trainer.hosts == 4)
                or (self.accelerator == "tpu-v5p-32" and self.trainer.hosts == 1
                    and (self.science_task == 'routing' or self.science_placement_backend == 'cpu'))
                or (self.accelerator == "tpu-v5p-64" and self.trainer.hosts == 1
                    and self.science_task == 'placement' and self.science_placement_backend == 'cpu')
                # Remote-only trainers grade CPU science on their own pool and leased farms.
                or (self.inference.remote_only and self.trainer.hosts == self.hosts
                    and (self.science_task in ('routing', 'ahc') or self.science_placement_backend == 'cpu')))
            if ((not self.bootstrap_only and (self.inference_only
                    or not science_shape))
                    or self.arena_grader_rank is not None or placement_ranks or self.adapter_count != 1):
                raise ValueError("Science training requires four trainer hosts on v6e-32/v4-64, one on v5p-32 for CPU grading, one on v5p-64 for CPU placement, or a remote-only trainer for routing, CPU placement or AHC")
            if self.science_task == 'ahc':
                # One box width everywhere: the client's contract must be the farms' AHC family (grade key includes it).
                slots = self.client_env.get('SCIENCE_AHC_SLOTS')
                family = self.grading_families.get('ahc', {}).get('cpus', AHC_BOX['program_cpus'])
                if slots is None or not slots.isdigit() or int(slots) + 1 != family:
                    raise ValueError(f"AHC training needs SCIENCE_AHC_SLOTS set to the farm box width "
                                     f"({family - 1} for a {family}-CPU AHC family); got {slots!r}")
            # TP8 uses the checkpoint loader's repeat-interleaved KV heads,
            # with tied gradients/Adam moments and native-shape adapter export.
            if (self.model_preset == "muse-glimmer-30b" and self.trainer.tp not in (1, 2)
                    and not (self.trainer.tp == 8 and self.trainer.logical_kv_heads == 8)):
                raise ValueError("Muse has two KV heads: use TP1/TP2 or TP8 with eight tied logical KV heads")
            if (self.accelerator == "tpu-v4-64" and self.model_preset in ("qwen3.5-27b", "qwen3.8-27b")
                    and not self.inference.ragged_conv1d):
                raise ValueError("v4 Qwen science requires ragged_conv1d: true; the pinned Pallas convolution uses unsupported v4 unpacking")
            if self.client_env.get("TTD_EVAL_BACKEND") != "local" or self.client_env.get("NUM_CPUS_PER_TASK") != "4":
                raise ValueError("Science environments dispatch their own Ray tasks; use local outer evaluation and four CPUs")
        if placement_ranks:
            if self.arena_grader_rank is not None:
                raise ValueError("cannot combine RG-LRU and placement grading roles in one profile")
            from tpu.science.placement_slots import chips_from_env
            chips_from_env(self.client_env)
            if len(set(placement_ranks)) != len(placement_ranks) or any(r < 0 or r >= self.hosts for r in placement_ranks):
                raise ValueError("placement ranks must be unique valid host ranks")
            if self.inference_only:
                if not self.inference_only_ranks or set(placement_ranks) & set(self.inference_only_ranks):
                    raise ValueError("placement requires explicit disjoint inference ranks")
            elif self.accelerator != "tpu-v5p-32" or any(r < self.trainer.hosts for r in placement_ranks):
                raise ValueError("training with placement requires disjoint v5p-32 grading hosts")
            if self.inference_hosts < 1:
                raise ValueError("placement must leave at least one inference host")
        if type(self.checkpoint_cleanup_timeout) is not int or self.checkpoint_cleanup_timeout < 0:
            raise ValueError("checkpoint_cleanup_timeout must be a nonnegative integer (0 disables)")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}", self.run_id):
            raise ValueError("run_id must be a safe unique name")
        expected = {"tpu-v4-64": 8, "tpu-v4-32": 4, "tpu-v5p-32": 4, "tpu-v5p-64": 8, "tpu-v6e-32": 8,
                    "tpu-v6e-8": 1, "cpu": 1}
        if self.assigned_host_ips:
            import ipaddress
            if (not (self.accelerator in ("tpu-v5p-64", "tpu-v6e-128", "tpu-v5p-16", "tpu-v6e-8") and self.hosts in (1, 2)
                     or self.od_v4_64_partition and self.inference.remote_only)
                    or len(self.assigned_host_ips) != self.hosts
                    or len(set(self.assigned_host_ips)) != self.hosts or not self.physical_node
                    or not self.single_bucket or not self.zone
                    or not (self.inference_only or self.inference.remote_only)):
                raise ValueError("assigned hosts require a single-host v5p-64 farm or one/two-host remote-only trainer")
            for ip in self.assigned_host_ips:
                if ipaddress.ip_address(ip).version != 4:
                    raise ValueError("assigned hosts require IPv4 addresses")
            if self.inference_only and self.hosts != 1:
                raise ValueError("assigned inference farms require one host")
            bounds = ("1,1,1",) if self.hosts == 1 else ("2,1,1", "1,2,1", "1,1,2")
            if not self.inference_only and (self.trainer.process_bounds not in bounds
                    or self.trainer.chip_bounds != "2,2,1"):
                raise ValueError("assigned v5p trainer requires four local chips per process and matching host bounds")
            if self.od_v4_64_partition:
                self._validate_od_v4_64_partition()
        elif self.physical_node:
            raise ValueError("physical_node requires assigned_host_ips")
        if type(self.grading_only) is not bool or (self.grading_only and not (
                self.inference_only and self.assigned_host_ips and self.hosts == 1 and self.grading.families)):
            raise ValueError("grading_only requires a single assigned-host inference-only farm with grading families")
        if not self.assigned_host_ips and expected.get(self.accelerator) != self.hosts and not self.od_v4_64_subset:
            raise ValueError("accelerator/host count mismatch")
        if self.zone and self.zone not in ACCELERATOR_ZONES.get(self.accelerator, ()):
            raise ValueError(f"zone {self.zone!r} is not a known zone for {self.accelerator}")
        if self.inference_only and self.trainer.hosts != 0:
            raise ValueError("inference-only profiles must declare zero trainer hosts")
        full_slice_trainer = self.inference.remote_only and self.trainer.hosts == self.hosts
        if not self.inference_only and not 0 < self.trainer.hosts < self.hosts and not full_slice_trainer:
            raise ValueError("require disjoint nonempty trainer and inference roles")
        if not self.inference_only and self.accelerator == "tpu-v4-64" and self.trainer.hosts != 4 and not self.od_v4_64_partition:
            raise ValueError("v4-64 currently requires the validated four-host row")
        if self.accelerator == "tpu-v5p-64" and not self.assigned_host_ips and (
                self.inference_only or self.trainer.hosts != 1
                or self.inference.hosts_per_engine != 1 or self.inference.tp != 4):
            raise ValueError("v5p-64 requires one trainer host and seven TP4 inference hosts")
        if (not self.inference_only and self.accelerator in ("tpu-v5p-32", "tpu-v4-32")
                and self.trainer.hosts not in (1, 2) and not full_slice_trainer):
            raise ValueError("32-core profiles support one or two trainer hosts")
        if not self.inference_only and self.accelerator == "tpu-v6e-32" and (
                self.trainer.hosts != 4 or self.trainer.process_bounds != "2,2,1"):
            # The legacy v6e-32 cell (tpu/jobman/cell_worker.sh via
            # run_qwen35_v6e32_grpo.sh) trains on hosts 0-3 as a 2,2,1 process
            # grid and serves on 4-7; that is the only split validated on v6e.
            raise ValueError("v6e-32 profiles use the validated four-host 2,2,1 trainer block")
        if not self.inference_only and self.trainer.tp * self.trainer.fsdp != self.trainer.hosts * self.chips_per_host:
            raise ValueError("trainer TP x FSDP must cover exactly the trainer chips")
        if type(self.inference.hosts_per_engine) is not int or self.inference.hosts_per_engine not in (1, 2):
            raise ValueError("inference.hosts_per_engine must be 1 or 2")
        if self.inference_hosts % self.inference.hosts_per_engine:
            raise ValueError("inference hosts must form whole engines (hosts_per_engine)")
        if not self.inference_only:
            bounds = [int(x) for x in self.trainer.process_bounds.split(",")]
            if len(bounds) != 3 or bounds[0] * bounds[1] * bounds[2] != self.trainer.hosts:
                raise ValueError("trainer process_bounds must multiply to the trainer host count")
        if self.inference.tp not in (2, 4, 8) or not 0 < self.inference.memory_utilization < 1:
            raise ValueError("require TP2/TP4/TP8 engines and a memory reserve")
        # Two TP2 engines per v5p host beat one TP4 engine (less cross-chip traffic): measured 2026-10-14 on
        # a v5p-32 with a 4x32 RQ4 load, Gemma -26% and Qwen3.5 -14% time to finish.
        if self.inference.tp == 2 and (self.model_preset not in ("muse-glimmer-30b", "gemma4-31b", "qwen3.5-27b")
                or self.accelerator not in ("tpu-v5p-32", "tpu-v5p-16")  # same 4-chip v5p hosts
                or self.inference.hosts_per_engine != 1 or self.inference.routing != "ingress" or self.arena_models):
            raise ValueError("TP2 requires single-host Muse, Gemma or Qwen3.5 v5p engines through ingress")
        if self.inference.tp == 8 and (self.accelerator != "tpu-v6e-8"
                or self.inference.hosts_per_engine != 1 or not self.inference_only):
            raise ValueError("TP8 inference requires a single-host inference-only v6e-8 profile")
        if self.inference.tp == 8 and self.model_preset in ("qwen3.5-27b", "qwen3.8-27b"):
            # Reproduced 2026-10-05: mixed prefill+decode batches halt the TP8
            # engine in a SparseCore program (RuntimeUnexpectedCoreHalt in
            # jit_step_fun_impl), independent of conv1d and collective offload.
            raise ValueError("Qwen3.5 v6e-8 farms must run two TP4 engines; TP8 halts in SparseCore under load")
        if self.inference.backend != "ray_serve":
            raise ValueError("native vLLM DP is not validated; no silent backend substitution")
        if self.inference.routing not in ("direct", "ingress"):
            raise ValueError("inference.routing must be 'direct' or 'ingress'")
        if type(self.inference.max_loras) is not int or self.inference.max_loras < 1:
            raise ValueError("inference.max_loras must be a positive integer")
        if type(self.inference.require_lease) is not bool:
            raise ValueError("inference.require_lease must be a boolean")
        if self.inference.require_lease and (not self.inference_only or self.inference.routing != "ingress"
                                           or self.arena_models):
            raise ValueError("leases require an inference-only farm through ingress")
        if (self.inference.require_lease or self.inference.remote_only) and self.inference.max_loras > MAX_LEASE_LORAS:
            raise ValueError(f"lease farms hold at most {MAX_LEASE_LORAS} adapters (inference.max_loras)")
        if type(self.inference.max_adapter_upload_bytes) is not int or self.inference.max_adapter_upload_bytes < 1:
            raise ValueError("max_adapter_upload_bytes must be a positive integer")
        if self.inference.max_sequences < 1 or self.inference.restart_limit < 0:
            raise ValueError("invalid inference limits")
        if self.inference.chunk_tokens < 1:
            raise ValueError("inference.chunk_tokens must be positive")
        if any(str(k) != k or str(v) != v for k, v in self.inference.engine_env.items()):
            raise ValueError("inference.engine_env must contain strings")
        if (self.inference.serving_runtime == "v0.32" and self.inference.batched_rpa_kernel
                and self.inference.prefix_caching):
            # On v0.32 the second sample of an n>1 request reads the wrong context when it lands a partial
            # hit during a chunked prefill (Muse, v4); v0.23 is clean and batched off is clean and as fast.
            raise ValueError("v0.32 prefix caching requires batched_rpa_kernel: false")
        if type(self.inference.unset_plugins) is not bool:
            raise ValueError("inference.unset_plugins must be a boolean")
        if not isinstance(self.inference.plugins, str):
            raise ValueError("inference.plugins must be a string")
        if not all(isinstance(a, str) for a in self.inference.extra_args):
            raise ValueError("inference.extra_args must contain strings")
        managed_flags = {"--tensor-parallel-size", "--pipeline-parallel-size", "--max-model-len",
                         "--max-num-seqs", "--max-num-batched-tokens", "--gpu-memory-utilization",
                         "--max-loras", "--max-lora-rank", "--port", "--host", "--served-model-name",
                         "--enable-prefix-caching", "--no-enable-prefix-caching",
                         "--enable-chunked-prefill", "--no-enable-chunked-prefill",
                         "--enable-lora", "--no-enable-lora", "--download-dir",
                         "--limit-mm-per-prompt", "--distributed-executor-backend",
                         "--data-parallel-size", "--skyrl-lora-dir", "--skyrl-ray-placement-hosts",
                         "--model"}
        aliases = {"-tp": "--tensor-parallel-size", "-pp": "--pipeline-parallel-size",
                   "-dp": "--data-parallel-size"}
        def normalized_flag(arg):
            flag = arg.split("=", 1)[0].replace("_", "-")
            return aliases.get(flag, flag)
        if any(normalized_flag(arg) in managed_flags for arg in self.inference.extra_args):
            raise ValueError("inference.extra_args conflicts with managed inference settings")
        if type(self.inference.serialize_model_and_sampling) is not bool:
            raise ValueError("serialize_model_and_sampling must be boolean")
        if not isinstance(self.inference.custom_token_buckets, str):
            raise ValueError("custom_token_buckets must be a string")
        if self.trainer.max_lora_rank < 0 or 0 < self.trainer.max_lora_rank < self.trainer.lora_rank:
            raise ValueError("trainer max_lora_rank must be 0 (= lora_rank) or >= lora_rank")
        if self.trainer.effective_max_lora_rank > self.inference.max_lora_rank:
            raise ValueError("inference cannot load the requested trainer LoRA rank")
        if self.trainer_env.get("TUNIX_LORA_MIX_GAMMA") and (
            self.trainer.effective_max_lora_rank < 2 * self.trainer.lora_rank
        ):
            raise ValueError("the LoRA mix stores two rank-r halves: set trainer.max_lora_rank and "
                             "inference.max_lora_rank to at least 2 x lora_rank")
        if self.trainer.max_target_length < 0 or 0 < self.trainer.max_target_length < self.trainer.sequence_length:
            raise ValueError("trainer max_target_length must be 0 (= sequence_length) or >= sequence_length")
        if self.trainer.sequence_length > self.inference.max_model_length:
            raise ValueError("inference context must cover trainer context")
        if min(self.trainer.max_concurrent_requests, self.trainer.lora_load_retries,
               self.trainer.request_timeout) < 1 or self.trainer.lora_load_retry_sleep < 0:
            raise ValueError("trainer request/retry settings must be positive")
        if not isinstance(self.trainer.maxtext_kwargs, dict):
            raise ValueError("trainer.maxtext_kwargs must be a mapping")
        if type(self.systemd_runtime) is not bool:
            raise ValueError("systemd_runtime must be boolean")
        if (type(self.storage_min_free_gib) is not int or self.storage_min_free_gib < 0
                or type(self.storage_reconcile_timeout) is not int or self.storage_reconcile_timeout < 0):
            raise ValueError("storage_min_free_gib and storage_reconcile_timeout must be nonnegative integers")
        if type(self.systemd_port) is not int or not 1024 <= self.systemd_port <= 65535:
            raise ValueError("invalid systemd coordinator port")
        if (type(self.systemd_peer_timeout) is not int or self.systemd_peer_timeout <= 0
                or type(self.systemd_shutdown_grace) is not int or self.systemd_shutdown_grace < 0):
            raise ValueError("invalid systemd lifecycle timeouts")
        if self.systemd_runtime:
            if (self.systemd_port in asdict(self.ports).values()
                    or self.ports.worker_min <= self.systemd_port <= self.ports.worker_max):
                raise ValueError("systemd coordinator port overlaps workload ports")
        if type(self.max_restarts_on_errors) is not int or not 0 <= self.max_restarts_on_errors <= 3:
            raise ValueError("max_restarts_on_errors must be an integer from 0 to 3")
        if type(self.checkpoint_resume) is not bool:
            raise ValueError("checkpoint_resume must be a boolean")
        if (type(self.resume_min_checkpoint_step) is not int or self.resume_min_checkpoint_step < 0
                or self.resume_min_checkpoint_step and not self.checkpoint_resume):
            raise ValueError("resume_min_checkpoint_step requires checkpoint_resume and a nonnegative integer")
        if type(self.serve_trainer_only) is not bool:
            raise ValueError("serve_trainer_only must be a boolean")
        if self.serve_trainer_only and (
                self.inference_only or self.adapter_count != 1 or self.inference.routing != "ingress"
                or not self.inference.external_pool_updates or not self.checkpoint_resume
                or self.bootstrap_layers or self.seed_pool_sha256 or self.resume_min_checkpoint_step
                or self.frozen_benchmark or self.arena_samples or self.bootstrap_only or self.attention_replay
                or self.stacked_probe or self.training_smoke):
            raise ValueError("serve_trainer_only needs one trainable adapter, ingress routing with external pool updates "
                             "and checkpoint_resume, and no bootstrap/seed pool/resume_min_checkpoint_step/frozen/"
                             "arena/attention-replay/stacked-probe/training-smoke mode")
        if not isinstance(self.runtime_baselines, dict) or set(self.runtime_baselines) - {"trainer", "serving", "client"}:
            raise ValueError("runtime_baselines supports trainer, serving and client inventories")
        if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.json", name)
               for name in self.runtime_baselines.values()):
            raise ValueError("runtime baseline filenames must be plain JSON filenames")
        # commands.maxtext_kwargs merges these extras after the validated mesh.
        # Matching legacy declarations are harmless; conflicting ones would
        # silently launch a different mesh from the profile and row sharding.
        for key, expected in (("ici_tensor_parallelism", self.trainer.tp),
                              ("ici_fsdp_parallelism", self.trainer.fsdp),
                              ("ici_context_parallelism", 1)):
            if key in self.trainer.maxtext_kwargs:
                value = self.trainer.maxtext_kwargs[key]
                if type(value) is not int or value != expected:
                    raise ValueError(f"trainer.maxtext_kwargs.{key}={value!r} "
                                     f"conflicts with the trainer mesh (expected {expected})")
        if not isinstance(self.trainer.extra_pins, list) or not all(
                isinstance(p, str) and "==" in p for p in self.trainer.extra_pins):
            raise ValueError("trainer.extra_pins must be a list of exact 'name==version' pins")
        if min(self.cache.trainer_gib, self.cache.inference_gib) < 64 or self.cache.reserve_gib < 128:
            raise ValueError("RAM cache requires >=64 GiB cap and >=128 GiB runtime reserve")
        if self.cache.hf_layout not in ("manifest", "snapshot"):
            raise ValueError("HF cache layout must be manifest or snapshot")
        if min(self.cache.process_count, self.cache.thread_count, self.cache.sync_seconds,
               self.log_seconds, self.setup_timeout, self.ready_timeout) <= 0:
            raise ValueError("concurrency and timeouts must be positive")
        # A farm without engines or trainer (grading only) restores no model or compile caches.
        caches = ((self.cache.hf, self.cache.orbax, self.cache.trainer_compile, self.cache.inference_compile)
                  if self.engines_per_host or not self.inference_only else ())
        for path in (self.bucket, self.base_bundle, *caches):
            if not path.startswith("gs://") or len(path.split("/")) < 3:
                raise ValueError(f"expected a GCS URI: {path}")
        if type(self.single_bucket) is not bool:
            raise ValueError("single_bucket must be boolean")
        group = self.inference.external_pool_discovery_group
        if not isinstance(group, str) or (group and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", group)):
            raise ValueError("inference.external_pool_discovery_group must be empty or a short lowercase slug")
        if self.single_bucket:
            self._validate_single_bucket()
        if not re.fullmatch(r"[0-9a-f]{64}", self.base_bundle_sha256):
            raise ValueError("pin the frozen base bundle by SHA256")
        values = asdict(self.ports)
        lo, hi = values.pop("worker_min"), values.pop("worker_max")
        if not 1024 <= lo <= hi <= 65535:
            raise ValueError("invalid Ray worker port range")
        ports = list(values.values())
        if len(ports) != len(set(ports)) or any(not 1024 <= p <= 65535 for p in ports):
            raise ValueError("port collision or invalid port")
        if any(lo <= p <= hi or p in (6379, 6380, 16379) for p in ports):
            raise ValueError("ports overlap worker range or existing workload/SkyPilot Ray")
        if any(str(k) != k or str(v) != v for k, v in self.client_env.items()):
            raise ValueError("client environment must contain strings")
        if self.is_recurrent_gemma:
            from urllib.parse import urlsplit
            url = urlsplit(self.client_env.get("ARENA_QUEUE_URL", ""))
            if self.arena_grader_rank is None and (url.scheme not in ("http", "https") or not url.hostname
                    or url.username or url.password or url.query or url.fragment):
                raise ValueError("RecurrentGemma requires an ARENA_QUEUE_URL HTTP(S) endpoint without credentials")
            if self.client_env.get("TTD_PROBLEM_TYPE", "") not in ("", "rg_lru"):
                raise ValueError("RecurrentGemma only supports rg_lru")
            if self.stacked_probe or self.inference_only:
                raise ValueError("RecurrentGemma requires a training client, not an inference/stacked probe")
            timeout = float(self.client_env.get("EVAL_TIMEOUT", "3600"))
            wait = float(self.client_env.get("ARENA_WAIT_TIMEOUT", str(timeout)))
            if not 0 < wait <= timeout < float("inf"):
                raise ValueError("Arena requires 0 < ARENA_WAIT_TIMEOUT <= EVAL_TIMEOUT < infinity")
        if any(str(k) != k or str(v) != v for k, v in self.trainer_env.items()):
            raise ValueError("trainer environment must contain strings")
        if type(self.trainer.backward_warmup) is not bool:
            raise ValueError("backward_warmup must be boolean")
        if self.trainer.backward_warmup:
            from .warmup_contract import shapes
            if self.adapter_count != 1 or self.trainer_env.get("TUNIX_LORA_MIX_GAMMA"):
                raise ValueError("backward warmup requires a single unmixed adapter")
            if self.client_env.get("TTD_WARMUP_FB", "0") != "0":
                raise ValueError("disable legacy dummy FB when using state-preserving warmup")
            if self.client_env.get("TTD_LOSS_FN", "importance_sampling") != "importance_sampling":
                raise ValueError("backward warmup currently requires importance_sampling")
            shapes(self.trainer.sequence_length, self.trainer.token_budget, self.trainer.fsdp,
                   uniform=int(self.trainer_env.get("TUNIX_UNIFORM_SEQ_LEN", self.trainer.sequence_length)),
                   buckets=[int(n) for n in self.trainer_env.get("TUNIX_SEQ_BUCKETS", self.trainer.seq_buckets).split(",") if n.strip()])
        if "TUNIX_ROW_SHARD" in self.trainer_env:
            if self.trainer_env["TUNIX_ROW_SHARD"] != str(self.trainer.fsdp):
                raise ValueError("TUNIX_ROW_SHARD conflicts with trainer.fsdp")
        # Topology and request/database identities are executor-owned. Allow
        # compiler and diagnostic knobs, but never a second source of topology.
        owned = {"TPU_PROCESS_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS", "TPU_PROCESS_ADDRESSES",
                 "TPU_PROCESS_PORT", "TPU_VISIBLE_CHIPS", "CLOUD_TPU_TASK_ID",
                 "SKYRL_TRAIN_PROCESS_ID", "SKYRL_DATABASE_URL", "SKYRL_FUTURE_BLOB_DIR"}
        if owned.intersection(self.trainer_env):
            raise ValueError("trainer_env cannot override executor topology or request storage")
        if owned.intersection(self.inference.engine_env):
            raise ValueError("engine_env cannot override executor topology")
        if {"VLLM_XLA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "VLLM_LORA_RESOLVER_CACHE_DIR",
            "VLLM_PLUGINS", "HF_HOME", "HF_HUB_OFFLINE", "RAY_ADDRESS", "RAY_NAMESPACE",
            "TPU_MULTIHOST_BACKEND", "VLLM_USE_RAY_EXECUTOR",
            "SKYRL_RAY_PLACEMENT_HOSTS"}.intersection(self.inference.engine_env):
            raise ValueError("engine_env cannot override executor cache, plugin or routing settings")
        flags = {"SKIP_JAX_PRECOMPILE": str(int(self.inference.skip_precompile)),
                 "USE_BATCHED_RPA_KERNEL": str(int(self.inference.batched_rpa_kernel)),
                 "USE_JAX_RAGGED_CONV1D": str(int(self.inference.ragged_conv1d)),
                 "CUSTOM_NUM_TOKENS_BUCKETS": self.inference.custom_token_buckets,
                 "SERIALIZE_MODEL_AND_SAMPLING": str(int(self.inference.serialize_model_and_sampling)),
                 "TPU_BACKEND_TYPE": self.inference.tpu_backend,
                 "MODEL_IMPL_TYPE": self.inference.model_impl}
        for key, expected in flags.items():
            if key in self.inference.engine_env and self.inference.engine_env[key] != expected:
                raise ValueError(f"engine_env {key} conflicts with inference configuration")
        if len(self.client_member_spec.split(":")) != 3 or not self.client_member_spec.startswith(self.model + ":"):
            raise ValueError("client_member_spec must be '<model>:<renderer>:<tag>' for the configured model")
        try:
            float(self.client_learning_rate)
        except ValueError:
            raise ValueError("client_learning_rate must be a float string") from None
        if not self.inference_only:
            budget = {key: int(value) for key, value in self.client_sampling_environment().items()}
            context = budget["TTD_M0_CONTEXT_WINDOW"]
            phase1 = budget["TTD_M0_PHASE1_MAX_TOKENS"]
            train_max = budget["TTD_M0_TRAIN_MAX_SEQ"]
            # TTD_M0_TRAIN_MAX_SEQ defaults to the client context. An explicit smaller value samples at the full context but
            # trains only datums that fit (the discover member DROPS longer ones, metric train/dropped_too_long; they still
            # count for search). Used by AHC Gemma on v6e pairs (11-29: a [2,28672] tile exceeds v6e HBM by ~70 MB).
            explicit_short = "TTD_M0_TRAIN_MAX_SEQ" in self.client_env and train_max < context
            if not (0 < context and 0 < train_max <= min(context, self.trainer.sequence_length)
                    and (explicit_short or context <= train_max)):
                raise ValueError("client context must fit the client training limit and trainer sequence length")
            if not 0 < budget["CONTEXT_WINDOW"] <= self.inference.max_model_length:
                raise ValueError("global client context must fit inference context")
            # The two-phase completer adds a closing cue and a 50-token buffer.
            if phase1 <= 0 or context - phase1 < 128:
                raise ValueError("phase-one cap must reserve at least 128 tokens for the answer cue and buffer")
        if not isinstance(self.retired_task_ids, list) or any(
            not isinstance(task, str) or not re.fullmatch(r"sky-managed-[A-Za-z0-9_.-]+_\d+-\d+", task)
            for task in self.retired_task_ids
        ):
            raise ValueError("retired_task_ids must contain exact managed task IDs verified terminal")
        for ip, audit in self.retired_processes.items():
            import ipaddress
            ipaddress.ip_address(ip)
            if not re.fullmatch(r"[a-f0-9-]{36}", audit.get("boot_id", "")):
                raise ValueError("retired processes require a host boot identity")
            for process in audit.get("processes", []):
                if (not isinstance(process.get("pid"), int) or process["pid"] <= 1 or
                    not isinstance(process.get("created"), (float, int)) or process["created"] <= 0 or
                    not re.fullmatch(r"[a-f0-9]{64}", process.get("command_sha256", ""))):
                    raise ValueError("retired processes require exact PID, start time and command hash")
        # Last, so every other field error is reported first; always on (region_guard.py).
        self._validate_regions()

    def for_inference_rank(self, rank):
        if not self.arena_models or rank not in self.inference_only_ranks:
            return self
        entry = self.arena_models[self.inference_only_ranks.index(rank) // self.arena_replicas_per_model]
        raw = self.to_dict()
        for key in ("model", "client_member_spec", "client_context_window",
                    "client_phase1_max_tokens", "client_learning_rate"):
            raw.pop(key)
        raw.update(model_preset=entry["model_preset"], arena_models=[],
                   trainer={"hosts": 0},
                   inference=entry.get("inference", {}),
                   cache={**raw["cache"], **entry.get("cache", {})})
        return Config.from_dict(raw)

    @property
    def served_models(self):
        if self.inference_only and not self.engines_per_host:
            return []  # a farm without engines serves no model (grading only)
        return ([PRESETS[e["model_preset"]].hf_model for e in self.arena_models]
                if self.arena_models else [self.model])

    @property
    def writes_back(self):
        """Whether hosts sync caches and run state to GCS. A farm without engines restores no caches and
        keeps its logs under ``root`` (della grading workers have no network)."""
        return bool(self.engines_per_host or not self.inference_only)

    @property
    def bootstrap_module(self):
        return 'tpu.swarm.ray_train.seed_bootstrap' if self.bootstrap_max_drafts else 'tpu.science.bootstrap'

    @property
    def chips_per_host(self):
        # v6e-8 is the sole single-VM eight-chip TPU shape supported by this
        # executor. The multihost slices expose four chips on every VM.
        # A CPU host has no chips: it serves no engines (a grading-only farm).
        if self.grading_only:
            return 0  # an assigned TPU host used only for grading: no engines, TPU devices never opened
        return 8 if self.accelerator == "tpu-v6e-8" else 0 if self.accelerator == "cpu" else 4

    @property
    def tpu_chips(self):
        """Physical TPU chips on one host of this accelerator, whatever the host is used for (chips_per_host is the
        chips ENGINES use, 0 on a grading-only host): 8 on a v6e-8, 0 on a CPU host, else 4."""
        return 8 if self.accelerator == "tpu-v6e-8" else 0 if self.accelerator == "cpu" else 4

    @property
    def engines_per_host(self):
        return self.chips_per_host // self.inference.tp

    def engine_slots(self, inference_ips):
        return [dict(ip=ip, slot=slot, port=self.ports.engine + slot,
                     key=ip if self.engines_per_host == 1 else f"{ip}:{self.ports.engine + slot}")
                for ip in inference_ips for slot in range(self.engines_per_host)]

    def engine_groups(self, inference_ips):
        """Inference hosts grouped into engines, in order; each group's first
        host runs the vLLM server and is the engine's address."""
        n = self.inference.hosts_per_engine
        return [list(inference_ips[i:i + n]) for i in range(0, len(inference_ips), n)]

    @property
    def effective_zone(self):
        return self.zone or ACCELERATOR_ZONES[self.accelerator][0]

    @property
    def placement_ranks(self):
        value = self.client_env.get("PLACEMENT_TPU_RANKS", "")
        return [int(r) for r in value.split(",")] if value else []

    @property
    def inference_hosts(self):
        if self.inference_only_ranks is not None:
            return len(self.inference_only_ranks)
        return (self.hosts - self.trainer.hosts - len(self.idle_ranks) - int(self.arena_grader_rank is not None)
                - len(self.placement_ranks) - int(self.science_task == "placement"
                                                and self.science_placement_backend == 'tpu'))

    def client_sampling_environment(self):
        defaults = {
            "CONTEXT_WINDOW": str(self.client_context_window),
            "TTD_M0_CONTEXT_WINDOW": str(self.client_context_window),
            "TTD_M0_TRAIN_MAX_SEQ": str(self.client_context_window),
            "TTD_M0_PHASE1_MAX_TOKENS": str(self.client_phase1_max_tokens),
        }
        return {key: self.client_env.get(key, value) for key, value in defaults.items()}

    @property
    def run_gcs(self):
        return f"{self.bucket.rstrip('/')}/ray-training/{self.run_id}"
