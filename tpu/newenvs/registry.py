"""One place for every per-problem and per-model setting of MOMO's new environments (Kakeya-128, AHC024).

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
        env={"KAKEYA_BUDGET_S": "300", "TTD_EVAL_BACKEND": "local"},
        inkling_extra_rule=(
            "Answer length: your final program must be at most 12,000 characters (about 300 lines, roughly 4,500 "
            "tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it grow "
            "from one version to the next."),
    ),
    "ahc024": Problem(
        name="ahc024", title="AtCoder AHC024 (ALE-Bench)",
        ttd_env="science_ahc", ttd_problem_type="ahc", grader_family="ahc", language="cpp",
        prompt_source="tpu/science/prompts/ahc/ahc024.txt (feedback.ahc_prompt)",
        extraction="tpu.science.feedback.ahc_extract_code (last complete ```cpp / ```c++ block after the boundary)",
        answer_cue=CPP_ANSWER_CUE, code_char_cap=12000, budget_s=2.0, grade_time_cap_s=240,
        num_cpus_per_task=4,
        env={"SCIENCE_AHC_SEED": "rowcol", "TTD_EVAL_BACKEND": "local"},
        inkling_extra_rule=(
            "Answer length: your final C++ program must be at most 12,000 characters (about 300 lines, roughly "
            "5,500 tokens); a longer program is rejected and scores nothing, so keep it compact and do not let it "
            "grow from one version to the next."),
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


# Campaign shape shared by every model: 16 groups x 32 per step, 25 steps, 5 seeds.
CAMPAIGN = dict(groups_per_batch=16, group_size=32, steps=25, seeds=5)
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
}


def run_list(phase: str = "phase1") -> list:
    """Every run of a phase, in a stable order: problem, model, seed and its run name ('<phase>-<problem>-<model>-s<seed>').
    Seed plumbing (LoRA / start-state seed env) is the launcher's job; this only enumerates the runs."""
    spec = PHASES[phase]
    return [dict(run=f"{phase}-{problem}-{model}-s{seed}", phase=phase, problem=problem, model=model, seed=seed,
                 kind=MODELS[model].kind, stop_step=spec["stop_step"])
            for problem in spec["problems"] for model in spec["models"] for seed in spec["seeds"]]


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
    return dict(sorted(env.items()))


def profile_fields(problem: str, model: str) -> dict:
    """ray_train profile fields for an on-prem (problem, model) trainer, client_env included; {} for Tinker."""
    m = MODELS[model]
    if m.kind != "onprem":
        return {}
    return json.loads(json.dumps(dict(m.profile, client_env=client_env(problem, model))))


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
