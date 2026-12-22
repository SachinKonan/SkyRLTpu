"""The new-environment registry: cue per problem, budgets per model kind, and agreement with the code it describes."""
import ast
import re
from pathlib import Path

import pytest

from tpu.newenvs import registry as R

ROOT = Path(__file__).resolve().parents[3]
ALL_MODELS = sorted(R.MODELS)


def _decoded(env_value):
    return env_value.encode().decode("unicode_escape")


@pytest.mark.parametrize("model", ALL_MODELS)
def test_ahc_sets_the_cpp_cue_for_every_model(model):
    env = R.client_env("ahc024", model)
    assert _decoded(env["TTD_ANSWER_CUE"]) == "Here is the final complete program:\n\n```cpp\n"
    assert env["TTD_ENV"] == "science_ahc" and env["TTD_PROBLEM_TYPE"] == "ahc"


@pytest.mark.parametrize("model", ALL_MODELS)
def test_kakeya_leaves_the_default_python_cue(model):
    env = R.client_env("kakeya", model)
    assert "TTD_ANSWER_CUE" not in env
    assert env["TTD_ENV"] == "kakeya_thin_triangles" and env["KAKEYA_BUDGET_S"] == "300"


def test_onprem_and_inkling_budgets_differ_as_specified():
    for problem in R.PROBLEMS:
        for name in ("gemma", "qwen", "muse"):
            env, fields = R.client_env(problem, name), R.profile_fields(problem, name)
            assert env["TTD_FIXED_THINK_TOKENS"] == "0"            # native rl28k budget, no fixed budget
            assert fields["client_context_window"] == 28672 and fields["client_phase1_max_tokens"] == 22528
            assert fields["inference"]["native_thinking_budget"] is True
            assert fields["client_learning_rate"] == "4e-5"
            assert env["TTD_ADV_ESTIMATOR"] == "piecewise_valid_entropic_centered_adaptive"
            assert (env["TTD_ADV_PIECEWISE_RHO"], env["TTD_ADV_PIECEWISE_INVALID_REWARD"]) == ("0.5", "0")
            assert "TTD_PROMPT_EXTRA_RULE" not in env              # TPU prompts unchanged
        ink = R.client_env(problem, "inkling")
        assert (ink["TTD_FIXED_THINK_TOKENS"], ink["TTD_FIXED_TOTAL_TOKENS"], ink["TTD_FIXED_BUDGET_FIT"]) == \
            ("22000", "32000", "1")                               # 22,000 think + 10,000 answer
        assert ink["TTD_M0_CONTEXT_WINDOW"] == "65536" and ink["TTD_INKLING_EFFORT"] == "0.8"
        assert ink["LEARNING_RATE"] == "5.4e-5" and ink["LORA_RANK"] == "32"
        assert ink["TTD_REJECT_TRUNCATED"] == "0"
        assert ink["TTD_ADV_ESTIMATOR"] == "piecewise_valid_entropic_centered"
        assert f"{R.PROBLEMS[problem].code_char_cap:,} characters" in ink["TTD_PROMPT_EXTRA_RULE"]
        assert R.profile_fields(problem, "inkling") == {}
    assert "C++" in R.client_env("ahc024", "inkling")["TTD_PROMPT_EXTRA_RULE"]
    assert "C++" not in R.client_env("kakeya", "inkling")["TTD_PROMPT_EXTRA_RULE"]


@pytest.mark.parametrize("problem", sorted(R.PROBLEMS))
def test_campaign_shape(problem):
    for model in ALL_MODELS:
        env = R.client_env(problem, model)
        groups = "8" if problem in ("janestreet", "craftax", "zapbench") else "16"   # JS, Craftax, ZAPBench: 8 x 32 (user)
        epochs = "20" if problem in ("craftax", "zapbench") else "25"     # 20 steps (train 0->10, frozen 10->20)
        assert (env["GROUPS_PER_BATCH"], env["GROUP_SIZE"], env["NUM_EPOCHS"]) == (groups, "32", epochs)
        assert env["TTD_LOSS_FN"] == "importance_sampling" and env["TTD_ANSWER_ONLY_CODE"] == "1"
        assert env["TTD_ANSWER_MODEL_FAMILY"] == R.MODELS[model].answer_family


def test_default_cue_matches_the_farm_and_the_completer():
    api = ast.parse((ROOT / "tpu/swarm/ray_train/thinking_budget/thinking_budget_api.py").read_text())
    farm = next(ast.literal_eval(n.value) for n in api.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "ANSWER_CUE")
    completers = (ROOT / "third_party/discover/ttt_discover/tinker_utils/completers.py").read_text()
    assert farm == R.DEFAULT_ANSWER_CUE
    assert f"ANSWER_CUE = {R.DEFAULT_ANSWER_CUE!r}".replace("'", '"') in completers
    # The completer decodes the env form back to the registry's cue.
    assert _decoded(R.encode_cue(R.CPP_ANSWER_CUE)) == R.CPP_ANSWER_CUE


def test_registry_matches_the_grader_code():
    config = (ROOT / "tpu/swarm/ray_train/config.py").read_text()
    families = ast.literal_eval(re.search(r"^GRADING_FAMILIES = (\(.*?\))", config, re.M).group(1))
    transport = (ROOT / "tpu/science/grading_transport.py").read_text()
    caps = ast.literal_eval(re.search(r"^DEFAULT_TIME_CAPS = (\{.*?\})", transport, re.M).group(1))
    boot = (ROOT / "tpu/swarm/ray_train/seed_bootstrap.py").read_text()
    for p in R.PROBLEMS.values():
        assert p.grader_family in families
        assert f"'{p.ttd_env}'" in boot
        if p.grader_family == "janestreet":
            # Its cap travels in each request (env.grade_farm time_cap_s), so grading_transport stays unchanged.
            from tpu.science.janestreet import settings as js
            w = js.WINDOWS["search"]
            assert w["wall_limit_s"] == p.budget_s and w["wall_limit_s"] + js.GRADE_MARGIN_S == p.grade_time_cap_s
            assert js.SOURCE_CAP == p.code_char_cap
            continue
        if p.grader_family == "zapbench":
            # Its cap travels in each request (env.grade_farm time_cap_s) too.
            from tpu.science.zapbench import settings as zb
            assert zb.TIME_BUDGET_S == p.budget_s and zb.MAX_SOURCE_CHARS == p.code_char_cap
            assert zb.deadline_s() + zb.GRADE_MARGIN_S <= p.grade_time_cap_s
            continue
        assert caps[p.grader_family] == p.grade_time_cap_s
    kakeya = (ROOT / "tpu/science/kakeya_env.py").read_text()
    assert f"CODE_CHAR_CAP = {R.PROBLEMS['kakeya'].code_char_cap}" in kakeya
    assert re.search(r"DEFAULT_BUDGET_S = 300\b", kakeya)
    assert f"source_chars={R.PROBLEMS['ahc024'].code_char_cap}" in (ROOT / "tpu/science/ahc_resources.py").read_text()


def test_json_export_is_current():
    assert R.EXPORT.read_text() == R.export_text()


def test_forced_transition_per_problem():
    assert R.forced_transition("ahc024", "<channel|>") == "<channel|>" + R.CPP_ANSWER_CUE
    assert R.forced_transition("kakeya", "\n</think>\n\n") == "\n</think>\n\n" + R.DEFAULT_ANSWER_CUE


def test_muse_is_an_onprem_rl28k_model():
    m = R.MODELS["muse"]
    assert (m.kind, m.renderer, m.answer_family) == ("onprem", "muse_glimmer_high_reasoning", "muse")
    assert m.model_id == "meta-models/Muse-Glimmer-30B" and m.generation == R.MODELS["gemma"].generation
    assert m.recipe == R.MODELS["qwen"].recipe and m.recipe["lora_rank"] == 32
    assert R.profile_fields("ahc024", "muse")["model_preset"] == "muse-glimmer-30b"
    config = (ROOT / "tpu/swarm/ray_train/config.py").read_text()
    assert '"muse-glimmer-30b": ModelPreset(' in config and 'hf_model="meta-models/Muse-Glimmer-30B"' in config
    assert _decoded(R.client_env("ahc024", "muse")["TTD_ANSWER_CUE"]) == R.CPP_ANSWER_CUE


@pytest.mark.parametrize("problem", sorted(R.PROBLEMS))
def test_reject_truncated_is_1_on_prem_and_0_for_inkling(problem):
    # User decision 2026-11-27: the on-prem rule of every tvg profile; Inkling keeps its production 0.
    for model in ("gemma", "qwen", "muse"):
        assert R.client_env(problem, model)["TTD_REJECT_TRUNCATED"] == "1"
        assert R.profile_fields(problem, model)["client_env"]["TTD_REJECT_TRUNCATED"] == "1"
        assert R.MODELS[model].recipe["reject_truncated"] == "1"
    assert R.client_env(problem, "inkling")["TTD_REJECT_TRUNCATED"] == "0"
    assert R.MODELS["inkling"].recipe["reject_truncated"] == "0"


def test_phase1_run_list():
    runs = R.run_list("phase1")
    assert len(runs) == 24 and len({r["run"] for r in runs}) == 24
    assert {(r["problem"], r["model"], r["seed"]) for r in runs} == {
        (p, m, s) for p in ("kakeya", "ahc024") for m in ("inkling", "gemma", "qwen", "muse") for s in (1, 2, 3)}
    assert all(r["stop_step"] == 12 for r in runs)
    assert sum(r["kind"] == "tinker" for r in runs) == 6
    assert runs[0]["run"] == "phase1-kakeya-inkling-s1"


# ------------------------------------------------------------------ Fable phase-1 review fixes (2026-11-28)
@pytest.mark.parametrize("model", ALL_MODELS)
def test_ahc_box_width_is_32_everywhere(model):
    env = R.client_env("ahc024", model)
    assert env["SCIENCE_AHC_SLOTS"] == "32"
    assert R.ahc_farm_family() == {"ahc": {"slots_per_host": 1, "cpus": 33, "memory_gib": 36}}
    config = (ROOT / "tpu/swarm/ray_train/config.py").read_text()
    assert "AHC_SLOTS = 32" in config
    assert "SCIENCE_AHC_SLOTS', '32'" in (ROOT / "tpu/science/training_env.py").read_text()


@pytest.mark.parametrize("model", ALL_MODELS)
def test_kakeya_never_grades_on_the_development_runner(model):
    env = R.client_env("kakeya", model)
    assert env["TTD_EVAL_BACKEND"] == ("farm" if R.MODELS[model].kind == "tinker" else "hybrid")
    if R.MODELS[model].kind == "onprem":
        grading = R.profile_fields("kakeya", model)["grading"]
        assert grading["families"] == {"kakeya": {"slots_per_host": 56}} and grading["service_cpus"] == 48
    assert R.kakeya_grading() == {"families": {"kakeya": {"slots_per_host": 56}}, "service_cpus": 48}


def test_run_list_carries_the_seed_env():
    for run in R.run_list("phase1"):
        env = run["client_env"]
        assert env["TTD_EXPLICIT_LORA_SEED"] == "1" and env["TTD_M0_LORA_SEED"] == str(run["seed"])
        assert env["SKYRL_RUN_ID"] == run["run"]


def test_campaign_storage_is_us_east5():
    assert R.CAMPAIGN["bucket"] == "gs://sk7524-tinker-tpu-us-east5" and R.CAMPAIGN["zone"] == "us-east5-a"
    for problem in R.PROBLEMS:
        assert R.profile_fields(problem, "gemma")["bucket"] == R.CAMPAIGN["bucket"]


TEMPLATE = ROOT / "tpu/swarm/ray_train/profiles/rebut-seedctl-erdos-qwen-s6.v5p128.json"


def _built(problem, model, seed):
    pytest.importorskip("jax")
    import json as _json
    from tpu.swarm.ray_train.config import Config
    template = _json.loads(TEMPLATE.read_text())
    run_id = f"phase1-{problem}-{model}-s{seed}"
    raw = R.build_profile(template, problem, model, seed, run_id)
    return raw, Config.from_dict(raw)


ONPREM_RUNS = [(r["problem"], r["model"], r["seed"]) for r in R.run_list("phase1") if r["kind"] == "onprem"]


def test_eighteen_onprem_runs():
    assert len(ONPREM_RUNS) == 18


@pytest.mark.parametrize("problem,model,seed", ONPREM_RUNS)
def test_every_onprem_phase1_trainer_profile_builds_and_validates(problem, model, seed, tmp_path):
    raw, config = _built(problem, model, seed)
    text = __import__("json").dumps(raw)
    assert "us-central1" not in text and raw["bucket"] == R.CAMPAIGN["bucket"]
    assert config.model_preset == R.MODELS[model].profile["model_preset"]
    assert (config.client_context_window, config.client_phase1_max_tokens) == (28672, 22528)
    env = config.client_env
    assert env["TTD_M0_LORA_SEED"] == str(seed) and env["TTD_EXPLICIT_LORA_SEED"] == "1"
    assert env["TTD_REJECT_TRUNCATED"] == "1" and "TTD_ERDOS_PROMPT" not in env
    from tpu.swarm.ray_train.commands import client_environment
    client = client_environment(config, tmp_path, "10.0.0.1")
    if problem == "kakeya":
        assert config.grading_families == {"kakeya": {"slots_per_host": 56, "cpus": 1, "memory_gib": 2,
                                                      "memory_max_gib": 4}}
        assert config.grading_service_cpus == 48 and client["TTD_EVAL_BACKEND"] == "hybrid"
    else:
        assert config.science_task == "ahc" and config.grading.farm_only and config.grading_farm_transport
        # 11-29: a farm-only AHC trainer must skip the trainer-side science setup (split_roles refused
        # remote_only + 'ahc' and crashed every AHC trainer at controller setup; the farms run readiness)
        assert config.science_host_setup is None
        # 12-05 (v8 MOMO-train): a remote-only AHC trainer that grades on its own boxes (farm_only off) also skips
        # the trainer-side role split/reference (they only know routing/placement); host preparation still runs
        # the trusted AHC readiness grade because 'ahc' stays in its science tasks.
        import dataclasses
        from tpu.science.package_training import science_tasks
        local = dataclasses.replace(config, grading=dataclasses.replace(config.grading, farm_only=False))
        assert local.inference.remote_only and local.science_host_setup is None and science_tasks(local) == ["ahc"]
        # 12-05 (v8): a MOMO-train trainer (serve_trainer_only, own AHC boxes) serves its boxes to the shared grading
        # list like a farm: Ray grading_ahc tokens on its hosts + the farm GradingService. farm_only / client-owning
        # trainers are unchanged (no AHC token, no service).
        from tpu.swarm.ray_train.bootstrap import workload_resources
        from tpu.swarm.ray_train.grading_service import grading_node_ips
        assert not config.trainer_serves_grading and "grading_ahc" not in workload_resources(config, 0)
        assert not local.trainer_serves_grading and "grading_ahc" not in workload_resources(local, 0)
        momo = dataclasses.replace(local, serve_trainer_only=True)
        assert momo.trainer_serves_grading and workload_resources(momo, 0)["grading_ahc"] == 1
        assert not dataclasses.replace(config, serve_trainer_only=True).trainer_serves_grading  # farm_only
        nodes = [dict(Alive=True, NodeManagerAddress="10.0.0.2", Resources={"grading_ahc": 1.0}),
                 dict(Alive=True, NodeManagerAddress="10.0.0.1", Resources={"grading_ahc": 1.0, "TPU": 4.0}),
                 dict(Alive=False, NodeManagerAddress="10.0.0.3", Resources={"grading_ahc": 1.0}),
                 dict(Alive=True, NodeManagerAddress="10.0.0.4", Resources={"TPU": 4.0})]
        assert grading_node_ips(momo.grading_families, nodes) == ["10.0.0.1", "10.0.0.2"]
        assert config.grading_families["ahc"]["cpus"] == 33 and client["SCIENCE_AHC_SLOTS"] == "32"
        from tpu.science.training_env import ahc_contract_from_env
        assert ahc_contract_from_env(client)["program_cpus"] == 33


@pytest.mark.parametrize("slots", [None, "64", "31"])
def test_ahc_trainer_refuses_a_box_width_that_is_not_the_farms(slots):
    pytest.importorskip("jax")
    import json as _json
    from tpu.swarm.ray_train.config import Config
    raw = R.build_profile(_json.loads(TEMPLATE.read_text()), "ahc024", "qwen", 1, "t")
    if slots is None:
        raw["client_env"].pop("SCIENCE_AHC_SLOTS")
    else:
        raw["client_env"]["SCIENCE_AHC_SLOTS"] = slots
    with pytest.raises(ValueError, match="SCIENCE_AHC_SLOTS"):
        Config.from_dict(raw)


def test_inkling_phase1_client_envs():
    runs = [r for r in R.run_list("phase1") if r["kind"] == "tinker"]
    assert len(runs) == 6
    for run in runs:
        env = run["client_env"]
        assert env["TTD_REJECT_TRUNCATED"] == "0" and env["TTD_FIXED_THINK_TOKENS"] == "22000"
        assert env["TTD_M0_LORA_SEED"] == str(run["seed"])
        if run["problem"] == "kakeya":
            assert env["TTD_EVAL_BACKEND"] == "farm" and env["KAKEYA_BUDGET_S"] == "300"
        else:
            assert env["SCIENCE_AHC_SLOTS"] == "32" and "```cpp" in _decoded(env["TTD_ANSWER_CUE"])


def test_prompts_match_the_registry_sha():
    pytest.importorskip("numpy")
    import hashlib
    from tpu.science.tools.probe_grade_kakeya import seed_prompt
    from tpu.science.training_env import candidate_prompt
    kakeya, ahc = seed_prompt(), candidate_prompt("ahc")
    assert "Runtime: Python 3.11, numpy 2.4, scipy 1.17. Use np.trapezoid (np.trapz was removed)." in kakeya
    assert hashlib.sha256(kakeya.encode()).hexdigest() == R.PROBLEMS["kakeya"].prompt_sha256
    assert hashlib.sha256(ahc.encode()).hexdigest() == R.PROBLEMS["ahc024"].prompt_sha256


def test_kakeya_preamble_aliases_np_trapz(monkeypatch):
    np = pytest.importorskip("numpy")
    from tpu.science import kakeya_verify as kv
    if hasattr(np, "trapz"):
        monkeypatch.delattr(np, "trapz")       # as on the farm runtime (numpy 2.4)
    source = kv.preamble(kv.keich_intercepts()) + "def run():\n    return float(np.trapz([1.0, 2.0, 3.0]))\n"
    namespace = {}
    exec(compile(source, "candidate", "exec"), namespace)
    assert namespace["run"]() == 4.0 and np.trapz is np.trapezoid


# ------------------------------------------------------------------ Kakeya readiness (2026-11-28): bubblewrap prep
@pytest.mark.parametrize("problem,model", [("kakeya", "gemma"), ("kakeya", "muse"), ("ahc024", "qwen")])
def test_trainer_preparation_installs_bubblewrap_for_kakeya(problem, model):
    from tpu.science.package_training import science_preparation, science_tasks
    raw, config = _built(problem, model, 1)
    tasks = science_tasks(config)
    _, prep = science_preparation(config)
    if problem == "kakeya":
        assert tasks == ["kakeya"]
        assert "install -y -qq bubblewrap" in prep and "command -v bwrap >/dev/null ||" in prep
    else:
        assert tasks == ["ahc"] and "prepare_ahc_host.sh" in prep   # AHC installs bubblewrap there


def test_kakeya_grading_only_farm_installs_bubblewrap():
    pytest.importorskip("jax")
    from tpu.swarm.ray_train.config import Config
    from tpu.science.package_training import science_preparation, science_tasks
    g = R.kakeya_grading()
    raw = dict(run_id="kgfarm-t", accelerator="tpu-v5p-16", hosts=1, grading_only=True, trainer={"hosts": 0},
               inference_only=True, inference_only_ranks=[0], systemd_runtime=True, checkpoint_cleanup_timeout=0,
               single_bucket=True, bucket=R.CAMPAIGN["bucket"], base_bundle=R.CAMPAIGN["bucket"] + "/code-bundles/x.tar.gz",
               base_bundle_sha256="0" * 64, root="~/.cache/kgfarm-t", model_preset="qwen3.5-27b",
               inference={"routing": "ingress", "require_lease": True, "restart_limit": 0},
               grading=dict(families=g["families"], service_cpus=g["service_cpus"]),
               cache={"reserve_gib": 304}, zone=R.CAMPAIGN["zone"], assigned_host_ips=["10.0.0.2"],
               physical_node="node-x")
    config = Config.from_dict(raw)
    assert science_tasks(config) == ["kakeya"] and config.grading_science_task is None   # generic package, slim hash
    assert "install -y -qq bubblewrap" in science_preparation(config)[1]


def test_train_limit_below_context_samples_long_but_trains_short():
    """11-29: AHC Gemma on v6e samples at 28,672 and trains only datums <= 24,576 (longer ones are dropped)."""
    pytest.importorskip("jax")
    import json as _json
    from tpu.swarm.ray_train.config import Config
    raw = R.build_profile(_json.loads(TEMPLATE.read_text()), "ahc024", "gemma", 1, "t")
    raw["trainer"].update(sequence_length=24576, max_target_length=24576, seq_buckets="24576")
    raw["client_env"].update(TTD_M0_TRAIN_MAX_SEQ="24576", TTD_TRAIN_MAX_SEQ="24576")
    cfg = Config.from_dict(raw)
    env = cfg.client_sampling_environment()
    assert int(env["TTD_M0_CONTEXT_WINDOW"]) == 28672 and int(env["TTD_M0_TRAIN_MAX_SEQ"]) == 24576
    raw["client_env"]["TTD_M0_TRAIN_MAX_SEQ"] = "28672"   # a training limit above the trainer's sequence length still fails
    with pytest.raises(ValueError, match="client training limit"):
        Config.from_dict(raw)
