"""One place for every per-problem and per-model setting of MOMO's new environments (Kakeya-128, AHC024, Jane Street).

Every consumer (probe sampler, on-prem RL clients/trainer profiles, the Inkling client, graders, reports) reads its
settings from here instead of copying constants, so a setting such as the forced-close answer cue cannot drift
between forks again. Change a value here, in branch agent/newenvs, through the integrator; never patch a copy.

    from tpu.newenvs.registry import client_env, profile_fields
    env = client_env('ahc024', 'gemma')        # exact client env vars for one (problem, model)
    fields = profile_fields('ahc024', 'gemma') # ray_train profile fields (on-prem only)

    python -m tpu.newenvs.registry --export tpu/newenvs/registry.json   # rewrite the JSON export
    python -m tpu.newenvs.registry --env ahc024 inkling                 # print one env as KEY=VALUE lines

No imports beyond the standard library: the registry must load on any host (della, farms, Tinker client boxes).
"""
from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path

# The default cue equals the farm's built-in default (thinking_budget_api.ANSWER_CUE) and the discover completers'
# ANSWER_CUE; a problem that sets no cue leaves TTD_ANSWER_CUE unset, so its prompts and transitions stay
# byte-identical to the Erdős/circuit runs.
DEFAULT_ANSWER_CUE = "Here is the final complete program:\n\n```python\n"
CPP_ANSWER_CUE = "Here is the final complete program:\n\n```cpp\n"

ROOT = Path(__file__).resolve().parents[2]
# The .py modules of build.GRADING_BUNDLE_FILES: the slim farm grading package (grader_sha256 9bcc360b... at 4700267c).
SLIM_GRADER_FILES = ("__init__.py", "ahc.py", "ahc_ray.py", "ahc_resources.py", "cgroup_limits.py", "core_pool.py",
                     "cpu_class.py", "cpu_slots.py", "farm_resources.py", "grading_dedup.py", "grading_transport.py",
                     "isolation.py", "kakeya_grade.py", "kakeya_runner.py", "kakeya_verify.py", "math_grade.py",
                     "math_runner.py", "placement_resources.py", "placement_runtime.py", "rewards.py",
                     "routing_resources.py", "unit.py", "worker.py")
EXPORT = Path(__file__).with_name("registry.json")


@dataclass(frozen=True)
class Problem:
    name: str
    title: str
    ttd_env: str                 # TTD_ENV: the client environment
    ttd_problem_type: str        # TTD_PROBLEM_TYPE ('' for Kakeya, as its tests and probe use)
    grader_family: str           # grading family (tpu/swarm/ray_train/config.py GRADING_FAMILIES)
    language: str
    prompt_source: str           # repo path of the prompt template / builder
    extraction: str              # the function that takes the program out of a reply
    answer_cue: str              # forced-close answer cue (TTD_ANSWER_CUE); DEFAULT_ANSWER_CUE = left unset
    code_char_cap: int           # grader-enforced source cap (longer programs score nothing)
    budget_s: float              # program budget: Kakeya wall-clock run budget; AHC per-case CPU limit
    grade_time_cap_s: int        # whole-grade cap (grading_transport.DEFAULT_TIME_CAPS)
    num_cpus_per_task: int       # NUM_CPUS_PER_TASK the env requires
    env: dict = field(default_factory=dict)            # problem client env (both model kinds)
    inkling_extra_rule: str = ""                       # Inkling-only TTD_PROMPT_EXTRA_RULE line
    prompt_sha256: str = ""                            # sha256 of the step-0 prompt (base text, no extra rule)

    @property
    def sets_cue(self) -> bool:
        return self.answer_cue != DEFAULT_ANSWER_CUE


PROBLEMS = {
    "kakeya": Problem(
        name="kakeya", title="HorizonMath thin-triangle Kakeya-128",
        ttd_env="kakeya_thin_triangles", ttd_problem_type="", grader_family="kakeya", language="python",
        prompt_source="tpu/science/kakeya_env.py (KakeyaEnv.get_question / render_prompt)",
        extraction="ttt_discover answer_only_code (last ```python block after the family's answer boundary)",
        answer_cue=DEFAULT_ANSWER_CUE, code_char_cap=12000, budget_s=300, grade_time_cap_s=390,
        num_cpus_per_task=1,
        # No TTD_EVAL_BACKEND here: 'local' is the development runner (unpinned, no core pool). client_env sets
        # 'hybrid' on-prem (the trainer's own kakeya family) and 'farm' for Inkling (its grading-only farms).
        env={"KAKEYA_BUDGET_S": "300"},
        inkling_extra_rule=(
            "Answer length: your final program must be at most 12,000 characters (about 300 lines, roughly 4,500 "
            "tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it grow "
            "from one version to the next."),
        # 2026-11-28: + "Runtime: Python 3.11, numpy 2.4, scipy 1.17. Use np.trapezoid (np.trapz was removed)."
        # (was dfa305da... at the probe; the probe's step-0 programs were graded with the old prompt).
        prompt_sha256="5734b611846cea92b3c243989186fddfd0a24aab0413c28716a9ab64804eeec0",
    ),
    "ahc024": Problem(
        name="ahc024", title="AtCoder AHC024 (ALE-Bench)",
        ttd_env="science_ahc", ttd_problem_type="ahc", grader_family="ahc", language="cpp",
        prompt_source="tpu/science/prompts/ahc/ahc024.txt (feedback.ahc_prompt)",
        extraction="tpu.science.feedback.ahc_extract_code (last complete ```cpp / ```c++ block after the boundary)",
        answer_cue=CPP_ANSWER_CUE, code_char_cap=12000, budget_s=2.0, grade_time_cap_s=240,
        num_cpus_per_task=4,
        # AHC is a science env: 'local' outer evaluation dispatches its own Ray / transport grades (config requires
        # it). SCIENCE_AHC_SLOTS is the box width every AHC farm family must match (33 CPUs, 36 GiB).
        env={"SCIENCE_AHC_SEED": "rowcol", "TTD_EVAL_BACKEND": "local", "SCIENCE_AHC_SLOTS": "32"},
        inkling_extra_rule=(
            "Answer length: your final C++ program must be at most 12,000 characters (about 300 lines, roughly "
            "5,500 tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it "
            "grow from one version to the next."),
        prompt_sha256="464feaf6bca33804aeab803aca59104477229697fa77552b3bdf6a0670fb7d2e",   # = the probe's
    ),
    # Jane Street online-update rule: graded on TPU grading-only farms (one persistent worker per chip; every window,
    # checkpoint, cap and chip layout in tpu/science/janestreet/settings.py). 8 groups x 32 per step (user).
    "janestreet": Problem(
        name="janestreet", title="Jane Street daily online-update rule for a frozen GRU ensemble",
        ttd_env="janestreet_online_update", ttd_problem_type="", grader_family="janestreet", language="python",
        prompt_source="tpu/science/janestreet/evaluator/prompts/janestreet_online_update.md (envsjs) + env.render_prompt parent/feedback",
        extraction="ttt_discover answer_only_code (last ```python block after the family's answer boundary)",
        answer_cue=DEFAULT_ANSWER_CUE, code_char_cap=8000, budget_s=1200, grade_time_cap_s=1800,
        num_cpus_per_task=1,
        env={"GROUPS_PER_BATCH": "8", "TTD_EVAL_BACKEND": "farm", "JANESTREET_WINDOW": "search",
             # The JS farms ship the slim grading package (build.GRADING_BUNDLE_FILES): every JS client, on-prem
             # or Inkling, hashes the same modules so its grader_sha256 matches theirs (= the slim Kakeya hash).
             "SKYRL_GRADER_HASH_FILES": ",".join(SLIM_GRADER_FILES)},
        inkling_extra_rule=(
            "Answer length: your final program must be at most 8,000 characters (about 200 lines, roughly 3,200 "
            "tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it grow "
            "from one version to the next."),
        # The step-0 prompt embeds the farm-graded seed feedback (the calibration is pending): no offline sha yet.
        prompt_sha256="",
    ),
    # Craftax-Classic (pixels, 1M steps) model-free RL learner: graded on TPU grading-only farms (one child process per
    # chip, 8 training seeds per grade; every cap and the pinned venv in tpu/science/craftax/settings.py).
    "craftax": Problem(
        name="craftax", title="Craftax-Classic model-free RL learner (pixels, 1M environment steps)",
        ttd_env="craftax_learner", ttd_problem_type="", grader_family="craftax", language="python",
        prompt_source="tpu/science/craftax/prompt.md + env.render_prompt parent history/feedback",
        extraction="ttt_discover answer_only_code (last ```python block after the family's answer boundary)",
        answer_cue=DEFAULT_ANSWER_CUE, code_char_cap=8500, budget_s=2700, grade_time_cap_s=5400,
        num_cpus_per_task=1,
        # 20 steps: RL training 0->10, then frozen generation 10->20 (user; handoff at step 10 like the abl chain).
        # TTD_GRADE_WAIT_TIMEOUT 172800 (the JS value): grading is the bottleneck and queues run hours deep; a wait
        # timeout would score queued grades 0 and corrupt the advantage (JS b2, 12-16).
        env={"GROUPS_PER_BATCH": "8", "NUM_EPOCHS": "20", "TTD_EVAL_BACKEND": "farm", "TTD_GRADE_WAIT_TIMEOUT": "172800",
             "TTD_SAFE_GRADE_MAX_WORKERS": "256",       # a whole 8x32 step in flight at once (grades are 12-70 min)
             "SKYRL_GRADER_HASH_FILES": ",".join(SLIM_GRADER_FILES)},
        inkling_extra_rule=(
            "Answer length: your final program must be at most 8,500 characters (about 210 lines, roughly 3,400 "
            "tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it grow "
            "from one version to the next."),
        # The step-0 prompt embeds the farm-graded seed feedback: no offline sha.
        prompt_sha256="",
    ),
    # ZAPBench whole-brain forecasting (frame-32 MAE, SimpleTES forecast() contract): graded on TPU v6e grading-only
    # farms (one child process per chip, 1200 s per program; every cap, the venv and the data in
    # tpu/science/zapbench/settings.py). Same schedule as Craftax: 8x32 per step, train 0->10, frozen 10->20.
    "zapbench": Problem(
        name="zapbench", title="ZAPBench whole-brain activity forecasting (32 frames ahead, frame-32 MAE)",
        ttd_env="zapbench_forecast", ttd_problem_type="", grader_family="zapbench", language="python",
        prompt_source="tpu/science/zapbench/prompt.md + env.render_prompt parent history/feedback",
        extraction="ttt_discover answer_only_code (last ```python block after the family's answer boundary)",
        answer_cue=DEFAULT_ANSWER_CUE, code_char_cap=12000, budget_s=1200, grade_time_cap_s=2700,
        num_cpus_per_task=1,
        # TTD_GRADE_WAIT_TIMEOUT 172800 (the JS/Craftax value): grading is the bottleneck; a wait timeout would score
        # queued grades 0 and corrupt the advantage (JS b2, 12-16).
        env={"GROUPS_PER_BATCH": "8", "NUM_EPOCHS": "20", "TTD_EVAL_BACKEND": "farm", "TTD_GRADE_WAIT_TIMEOUT": "172800",
             "TTD_SAFE_GRADE_MAX_WORKERS": "256",       # a whole 8x32 step in flight at once (grades ~5-22 min)
             "SKYRL_GRADER_HASH_FILES": ",".join(SLIM_GRADER_FILES)},
        inkling_extra_rule=(
            "Answer length: your final Python program must be at most 12,000 characters (about 300 lines, roughly "
            "4,500 tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it "
            "grow from one version to the next."),
        # The step-0 prompt embeds the farm-graded seed feedback: no offline sha.
        prompt_sha256="",
    ),
}


@dataclass(frozen=True)
class Model:
    name: str
    kind: str                    # 'onprem' (TPU farms, rl28k native budget) or 'tinker' (Inkling production)
    model_id: str
    renderer: str
    answer_family: str           # TTD_ANSWER_MODEL_FAMILY
    generation: dict             # what the sampler does
    recipe: dict                 # RL recipe
    env: dict                    # model client env (problem-independent)
    profile: dict = field(default_factory=dict)        # ray_train profile fields (on-prem)


# Campaign shape shared by every model: 16 groups x 32 per step, 25 steps, 5 seeds. Storage: the us-east5 bucket
# (the slices are in us-east5; templates such as the seedctl v5p profile point at us-central1: cross-region egress).
CAMPAIGN = dict(groups_per_batch=16, group_size=32, steps=25, seeds=5, bucket="gs://sk7524-tinker-tpu-us-east5",
                zone="us-east5-a")
TEMPLATE_BUCKETS = ("gs://sk7524-tinker-tpu-us-central1",)

# Grading layout (Fable S1): every Kakeya grading host, trainers and Inkling's grading-only farms alike, runs 56
# one-physical-core Kakeya slots beside a 48-CPU service block (v5p: 104 - 48 = 56 whole cores), so all models are
# graded under the same contract and load. AHC boxes are 32 wide (33 cores, 36 GiB), graded on farms only.
KAKEYA_SLOTS = 56
KAKEYA_SERVICE_CPUS = 48
AHC_BOX = dict(slots=32, cpus=33, memory_gib=36)
_CAMPAIGN_ENV = {"GROUPS_PER_BATCH": "16", "GROUP_SIZE": "32", "NUM_EPOCHS": "25"}

# rl28k (on-prem Gemma / Qwen): 28,672 context, 22,528 phase-1 (thinking incl. prompt), native farm budget.
_RL28K_GEN = dict(context_window=28672, phase1_max_tokens=22528, temperature=1.0, budget="native",
                  fixed_think_tokens=None, fixed_total_tokens=None)
_RL28K_RECIPE = dict(learning_rate="4e-5", lora_rank=32, loss_fn="importance_sampling",
                     adv_estimator="piecewise_valid_entropic_centered_adaptive", piecewise_rho="0.5",
                     piecewise_invalid_reward="0", reject_truncated="1")
_RL28K_ENV = {
    **_CAMPAIGN_ENV,
    "TTD_LOSS_FN": "importance_sampling",
    "TTD_ADV_ESTIMATOR": "piecewise_valid_entropic_centered_adaptive",
    "TTD_ADV_PIECEWISE_RHO": "0.5",
    "TTD_ADV_PIECEWISE_INVALID_REWARD": "0",
    "TTD_ANSWER_ONLY_CODE": "1",
    "TTD_MIN_THINK_TOKENS": "0",
    "TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE": "0",
    # User decision 2026-11-27: the on-prem rule of every tvg Erdős / circuit profile (Inkling keeps its own 0).
    "TTD_REJECT_TRUNCATED": "1",
    # The rl28k budget is native (farm-enforced); a fixed budget would change it.
    "TTD_FIXED_THINK_TOKENS": "0", "TTD_FIXED_TOTAL_TOKENS": "0", "TTD_FIXED_BUDGET_FIT": "0",
}
_RL28K_PROFILE = dict(client_context_window=28672, client_phase1_max_tokens=22528, client_learning_rate="4e-5",
                      inference=dict(native_thinking_budget=True, max_model_length=28672))
# HF weight caches in the campaign bucket (the paths the tvg / rebuttal east5 profiles use).
HF_CACHE = {"gemma": "hf-cache-gemma4-v1", "qwen": "hf-cache-qwen35-v1", "muse": "hf-cache-muse-glimmer-v1"}

# Inkling-2-Mini production (Tinker): fixed 22,000 thinking + 10,000 answer in a 65,536 context, FIT=1.
_INKLING_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
_INKLING_GEN = dict(context_window=65536, phase1_max_tokens=65536, temperature=1.0, budget="fixed",
                    fixed_think_tokens=22000, fixed_total_tokens=32000, fixed_budget_fit=1, effort=0.8)
_INKLING_RECIPE = dict(learning_rate="5.4e-5", lora_rank=32, loss_fn="importance_sampling",
                       adv_estimator="piecewise_valid_entropic_centered", reject_truncated="0", kl_penalty_coef="0")
_INKLING_ENV = {
    **_CAMPAIGN_ENV,
    "TTD_ENSEMBLE_MODELS": f"{_INKLING_ID}|tml_v0|inkling",
    "TTD_INKLING_EFFORT": "0.8",
    "CONTEXT_WINDOW": "65536", "TTD_M0_CONTEXT_WINDOW": "65536", "TTD_M0_TRAIN_MAX_SEQ": "65536",
    "TTD_M0_PHASE1_MAX_TOKENS": "65536",
    "TTD_FIXED_THINK_TOKENS": "22000", "TTD_FIXED_TOTAL_TOKENS": "32000", "TTD_FIXED_BUDGET_FIT": "1",
    "LEARNING_RATE": "5.4e-5", "LORA_RANK": "32", "KL_PENALTY_COEF": "0",
    "TTD_LOSS_FN": "importance_sampling",
    "TTD_ADV_ESTIMATOR": "piecewise_valid_entropic_centered",
    "TTD_REJECT_TRUNCATED": "0",
    "TTD_ANSWER_ONLY_CODE": "1",
    "TTD_MIN_THINK_TOKENS": "0",
}

MODELS = {
    "gemma": Model(name="gemma", kind="onprem", model_id="google/gemma-4-31B-it", renderer="gemma4",
                   answer_family="gemma", generation=_RL28K_GEN, recipe=_RL28K_RECIPE,
                   env={**_RL28K_ENV, "TTD_ANSWER_MODEL_FAMILY": "gemma"},
                   profile=dict(_RL28K_PROFILE, model_preset="gemma4-31b")),
    "qwen": Model(name="qwen", kind="onprem", model_id="Qwen/Qwen3.5-27B", renderer="qwen3",
                  answer_family="qwen", generation=_RL28K_GEN, recipe=_RL28K_RECIPE,
                  env={**_RL28K_ENV, "TTD_ANSWER_MODEL_FAMILY": "qwen"},
                  profile=dict(_RL28K_PROFILE, model_preset="qwen3.5-27b")),
    "muse": Model(name="muse", kind="onprem", model_id="meta-models/Muse-Glimmer-30B",
                  renderer="muse_glimmer_high_reasoning", answer_family="muse", generation=_RL28K_GEN,
                  recipe=_RL28K_RECIPE, env={**_RL28K_ENV, "TTD_ANSWER_MODEL_FAMILY": "muse"},
                  profile=dict(_RL28K_PROFILE, model_preset="muse-glimmer-30b")),
    "inkling": Model(name="inkling", kind="tinker", model_id=_INKLING_ID, renderer="tml_v0",
                     answer_family="inkling", generation=_INKLING_GEN, recipe=_INKLING_RECIPE,
                     env={**_INKLING_ENV, "TTD_ANSWER_MODEL_FAMILY": "inkling"}),
}

# Phases of the campaign (user, 2026-11-27). Phase 1: every model x 3 seeds x both problems to step 12; at step 12
# the user picks Qwen or Muse per problem for what follows. stop_step is where the phase ends; the runs' own
# NUM_EPOCHS stays the campaign's 25 so a chosen run can continue from its checkpoint.
PHASES = {
    "phase1": dict(models=("inkling", "gemma", "qwen", "muse"), seeds=(1, 2, 3), problems=("kakeya", "ahc024"),
                   stop_step=12),
    # Jane Street joins MOMO phase 1 on its own TPU grading farms. User 2026-11-28: start 4 runs (Gemma, Qwen, Muse,
    # Inkling) at seed 1 only; seeds 2-3 are held until the user says so (move them into seeds then).
    "phase1js": dict(models=("inkling", "gemma", "qwen", "muse"), seeds=(1,), held_seeds=(2, 3),
                     problems=("janestreet",), stop_step=12),
    # User 2026-12-01: JS seed 2 for the non-Muse models (Inkling, Gemma, Qwen3.5), same recipe as seed 1.
    "phase1js2": dict(models=("inkling", "gemma", "qwen"), seeds=(2,), problems=("janestreet",), stop_step=25,
                      run_prefix="phase1js"),
    # User 2026-11-29 (Kakeya step-12 call: Muse over Qwen): Kakeya seeds 4-5 for the kept models, fresh from step 0,
    # same recipe as phase1 (run names phase1-kakeya-<model>-s4/s5 so they sit beside seeds 1-3), to step 25.
    "phase1k45": dict(models=("inkling", "gemma", "muse"), seeds=(4, 5), problems=("kakeya",), stop_step=25,
                      run_prefix="phase1"),
    # User 2026-11-29 (AHC step-12 call: Muse over Qwen, step-12 bests Muse .4656/.4657/.4629 vs Qwen .2150/.3176/.4371):
    # AHC024 seeds 4-5 for the kept models, fresh from step 0, to step 25.
    "phase1a45": dict(models=("inkling", "gemma", "muse"), seeds=(4, 5), problems=("ahc024",), stop_step=25,
                      run_prefix="phase1"),
}


def seed_env(seed: int) -> dict:
    """Per-run seed env: the LoRA init seed (takes effect only with TTD_EXPLICIT_LORA_SEED=1). Farm sampling is not
    seedable, so seeds are replicates of one configuration."""
    return {"TTD_EXPLICIT_LORA_SEED": "1", "TTD_M0_LORA_SEED": str(int(seed))}


def run_list(phase: str = "phase1") -> list:
    """Every run of a phase, in a stable order: problem, model, seed, its run name ('<phase>-<problem>-<model>-s<seed>')
    and its exact client env (client_env + seed_env + SKYRL_RUN_ID)."""
    spec = PHASES[phase]
    prefix = spec.get("run_prefix", phase)
    return [dict(run=f"{prefix}-{problem}-{model}-s{seed}", phase=phase, problem=problem, model=model, seed=seed,
                 kind=MODELS[model].kind, stop_step=spec["stop_step"],
                 client_env=run_client_env(problem, model, seed, f"{prefix}-{problem}-{model}-s{seed}"))
            for problem in spec["problems"] for model in spec["models"] for seed in spec["seeds"]]


def run_client_env(problem: str, model: str, seed: int, run_id: str) -> dict:
    return dict(sorted({**client_env(problem, model), **seed_env(seed), "SKYRL_RUN_ID": run_id}.items()))


def encode_cue(cue: str) -> str:
    """The env form of a cue (newlines as backslash-n); the completer decodes it with unicode_escape."""
    return cue.encode("unicode_escape").decode()


def client_env(problem: str, model: str) -> dict:
    """The exact client env vars for one (problem, model). Unset keys are the discover defaults."""
    p, m = PROBLEMS[problem], MODELS[model]
    env = {**m.env, **p.env, "TTD_ENV": p.ttd_env, "TTD_PROBLEM_TYPE": p.ttd_problem_type,
           "NUM_CPUS_PER_TASK": str(p.num_cpus_per_task)}
    if p.sets_cue:
        env["TTD_ANSWER_CUE"] = encode_cue(p.answer_cue)
    if m.kind == "tinker" and p.inkling_extra_rule:
        env["TTD_PROMPT_EXTRA_RULE"] = p.inkling_extra_rule
    if p.grader_family == "kakeya":
        env["TTD_EVAL_BACKEND"] = "farm" if m.kind == "tinker" else "hybrid"
    return dict(sorted(env.items()))


def kakeya_grading() -> dict:
    """The one Kakeya grading layout (trainer hosts and grading-only farms): 56 physical-core slots, 48 service CPUs."""
    return dict(families={"kakeya": {"slots_per_host": KAKEYA_SLOTS}}, service_cpus=KAKEYA_SERVICE_CPUS)


def janestreet_farm_family() -> dict:
    """The Jane Street family every JS grading-only farm declares: one slot per TPU chip (4 per host)."""
    return {"janestreet": {"slots_per_host": 4}}


def craftax_farm_family(slots_per_host: int = 4) -> dict:
    """The Craftax family a Craftax grading-only farm declares: one slot per TPU chip (4 per v6e-128/v5p host, 8 on a
    v6e-8)."""
    return {"craftax": {"slots_per_host": slots_per_host}}


def zapbench_farm_family(slots_per_host: int = 4) -> dict:
    """The ZAPBench family a ZAPBench grading-only farm declares: one slot per TPU v6e chip (4 per v6e-128 host, 8 on
    a v6e-8)."""
    return {"zapbench": {"slots_per_host": slots_per_host}}


def ahc_farm_family() -> dict:
    """The AHC family every AHC farm declares (one 32-wide box per host)."""
    return {"ahc": {"slots_per_host": 1, "cpus": AHC_BOX["cpus"], "memory_gib": AHC_BOX["memory_gib"]}}


def profile_fields(problem: str, model: str) -> dict:
    """ray_train profile fields for an on-prem (problem, model) trainer, client_env included; {} for Tinker.

    The grading block is explicit, so a profile cloned from a math template cannot keep grading Kakeya through an
    unpinned family: Kakeya trainers grade their own candidates on the trainer host (kakeya_grading); AHC trainers
    grade only on farms (farm_only; the trainer host holds no AHC box). Storage is the campaign bucket."""
    m, p = MODELS[model], PROBLEMS[problem]
    if m.kind != "onprem":
        return {}
    if p.grader_family == "kakeya":
        grading = dict(kakeya_grading(), farm_transport=False, farm_only=False)
    elif p.grader_family == "janestreet":
        # TPU grading only on the JS farms; the trainer host holds no worker.
        grading = dict(families=janestreet_farm_family(), farm_transport=True, farm_only=True)
    elif p.grader_family == "craftax":
        # TPU grading only on the Craftax farms; the trainer host grades nothing.
        grading = dict(families=craftax_farm_family(), farm_transport=True, farm_only=True)
    elif p.grader_family == "zapbench":
        # TPU grading only on the ZAPBench farms; the trainer host grades nothing.
        grading = dict(families=zapbench_farm_family(), farm_transport=True, farm_only=True)
    else:
        # The family only routes grades (farm_only: no local slots, no box on the trainer host).
        grading = dict(families=ahc_farm_family(), farm_transport=True, farm_only=True)
    return json.loads(json.dumps(dict(m.profile, client_env=client_env(problem, model), grading=grading,
                                      bucket=CAMPAIGN["bucket"], zone=CAMPAIGN["zone"])))


def _rebucket(value):
    if isinstance(value, str):
        for old in TEMPLATE_BUCKETS:
            value = value.replace(old, CAMPAIGN["bucket"])
        return value
    if isinstance(value, dict):
        return {k: _rebucket(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebucket(v) for v in value]
    return value


def build_profile(template: dict, problem: str, model: str, seed: int, run_id: str) -> dict:
    """A full on-prem trainer profile dict from a template (e.g. the seedctl v5p trainer profile): profile_fields
    merged over it (client_env replaced, not merged, so no template key such as TTD_ERDOS_PROMPT survives), the
    run's seed env and ids, every template bucket path moved to the campaign bucket. Host placement, bundle, farm
    compatibility and discovery group stay the launcher's (template) values."""
    raw = _rebucket(json.loads(json.dumps(template)))
    fields = profile_fields(problem, model)
    if not fields:
        raise ValueError(f"{model} is not an on-prem model")
    inference = dict(raw.get("inference") or {}, **fields.pop("inference"))
    # Template grading keys (local_systemd, isolation, ...) stay; families / transport / service block are ours.
    grading = dict({k: v for k, v in (raw.get("grading") or {}).items() if k != "families"}, **fields.pop("grading"))
    client = run_client_env(problem, model, seed, run_id)
    keep = {k: v for k, v in (template.get("client_env") or {}).items()
            if k in ("TTD_SAFE_GRADE_MAX_WORKERS", "EVAL_TIMEOUT", "SKYRL_OPEN_GRADING", "SKYRL_OPEN_GRADING_K",
                     "SKYRL_GRADING_REGISTRY", "TTD_RESUME_STRICT", "SAVE_EVERY", "TTD_FLATLINE_STOP", "TTD_WARMUP_FB")}
    root = f"~/.cache/{run_id}"
    raw.update(fields, inference=inference, grading=grading, run_id=run_id, root=root,
               client_env=dict(sorted({**keep, **client,
                                       "TTD_SICK_MARKER": f"/home/gcpuser/.cache/{run_id}/runs/{run_id}/ENGINE-SICK"}.items())))
    bucket = CAMPAIGN["bucket"]
    raw["cache"] = dict(raw.get("cache") or {}, hf=f"{bucket}/{HF_CACHE[model]}",
                        trainer_compile=f"{bucket}/newenvs/v5p-trainer-compile-{model}-rl28k",
                        inference_compile=f"{bucket}/newenvs/{run_id}/unused-inference-compile")
    return raw


def forced_transition(problem: str, think_close: str) -> str:
    """What the farm injects for this problem after a model's thinking close (discover _forced_transition_text)."""
    return think_close + PROBLEMS[problem].answer_cue


def export() -> dict:
    return dict(
        note="Generated by `python -m tpu.newenvs.registry --export`; edit registry.py, never this file.",
        campaign=CAMPAIGN, default_answer_cue=DEFAULT_ANSWER_CUE,
        problems={k: dict(asdict(v), sets_cue=v.sets_cue) for k, v in PROBLEMS.items()},
        models={k: asdict(v) for k, v in MODELS.items()},
        client_env={f"{p}/{m}": client_env(p, m) for p in PROBLEMS for m in MODELS},
        grading=dict(kakeya=kakeya_grading(), ahc_farm_family=ahc_farm_family(),
                     janestreet_farm_family=janestreet_farm_family(), craftax_farm_family=craftax_farm_family(),
                     zapbench_farm_family=zapbench_farm_family()),
        phases={k: dict(v, runs=run_list(k)) for k, v in PHASES.items()},
    )


def export_text() -> str:
    return json.dumps(export(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", type=Path, nargs="?", const=EXPORT, help="write the JSON export")
    parser.add_argument("--check", action="store_true", help="fail if the JSON export is stale")
    parser.add_argument("--env", nargs=2, metavar=("PROBLEM", "MODEL"), help="print KEY=VALUE client env lines")
    args = parser.parse_args(argv)
    if args.export:
        args.export.write_text(export_text())
    if args.check and EXPORT.read_text() != export_text():
        raise SystemExit(f"{EXPORT} is stale: run python -m tpu.newenvs.registry --export")
    if args.env:
        for key, value in client_env(*args.env).items():
            print(f"{key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
