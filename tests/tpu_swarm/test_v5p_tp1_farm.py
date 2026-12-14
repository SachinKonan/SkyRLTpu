from pathlib import Path

import pytest

from tpu.swarm.ray_train.commands import inference_environment
from tpu.swarm.ray_train.config import Config


def v5p_tp1_config(**overrides):
    raw = dict(
        run_id="selffarm-qwen9b-test", accelerator="tpu-v5p-16", hosts=1, zone="us-east5-a",
        bucket="gs://sk7524-tinker-tpu-us-east5", base_bundle="gs://sk7524-tinker-tpu-us-east5/test/base.tar.gz", base_bundle_sha256="a" * 64,
        model_preset="qwen3.5-27b", model="Qwen/Qwen3.5-9B", client_member_spec="Qwen/Qwen3.5-9B:qwen3:qwen",
        trainer={"hosts": 0}, inference_only=True, inference_only_ranks=[0], assigned_host_ips=["10.0.0.1"],
        physical_node="test-v5p16-node", single_bucket=True,
        inference=dict(tp=1, max_sequences=128, max_model_length=28672, native_thinking_budget=True,
                       routing="ingress", max_loras=4, require_lease=True, external_pool_attestation=True,
                       serving_runtime="v0.32"),
        cache=dict(hf="gs://sk7524-tinker-tpu-us-east5/test/hf", hf_layout="snapshot", orbax="gs://sk7524-tinker-tpu-us-east5/test/orbax",
                   trainer_compile="gs://sk7524-tinker-tpu-us-east5/test/train", inference_compile="gs://sk7524-tinker-tpu-us-east5/test/infer"))
    raw["inference"].update(overrides.pop("inference", {}))
    raw.update(overrides)
    return Config.from_dict(raw)


def test_v5p_tp1_runs_one_engine_per_chip():
    config = v5p_tp1_config()
    assert config.engines_per_host == 4
    slots = config.engine_slots(["10.0.0.1"])
    assert [s["port"] for s in slots] == [24801, 24802, 24803, 24804]
    envs = [inference_environment(config, Path("/tmp/r"), Path("/tmp/r/run"), slot=s) for s in range(4)]
    assert [e["TPU_VISIBLE_CHIPS"] for e in envs] == ["0", "1", "2", "3"]
    assert {e["TPU_CHIPS_PER_PROCESS_BOUNDS"] for e in envs} == {"1,1,1"}
    assert len({e["TPU_PROCESS_PORT"] for e in envs}) == 4
    with pytest.raises(ValueError, match="invalid TP1 engine slot"):
        inference_environment(config, Path("/tmp/r"), Path("/tmp/r/run"), slot=4)


def test_tp1_is_limited_to_qwen9b_v5p_inference_farms():
    with pytest.raises(ValueError, match="TP1 requires"):
        v5p_tp1_config(model="Qwen/Qwen3.5-27B", client_member_spec="Qwen/Qwen3.5-27B:qwen3:qwen")
    with pytest.raises(ValueError, match="TP1 requires"):
        v5p_tp1_config(accelerator="tpu-v6e-128")
    with pytest.raises(ValueError, match="TP1 requires"):
        v5p_tp1_config(inference={"routing": "direct"})
