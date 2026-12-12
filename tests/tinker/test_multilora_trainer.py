"""One tunix trainer holding several LoRA adapters on one base (CPU, tiny shared base).

Runs the production TunixBackend methods (create/delete, the NNX forward-backward
driver the MaxText trainers use, optimizer step, checkpoint save/load, sampler
save) on a tiny model. Each adapter is resumed from its own saved training state
(weights + Adam), trained one request at a time, checkpointed and exported on
its own.
"""

import ast
import gc
import io
import json
import logging
import os
import tarfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from skyrl.backends import lora_mix
from skyrl.backends.renderer import render_model_input
from skyrl.backends.utils import pad_batch, pad_to_fsdp
from skyrl.tinker import types
from skyrl.tinker.engine import prepare_model_pass_batch
from skyrl.tinker.loss_fns import LOSS_FUNCTIONS, LossFnConfig
from skyrl.tinker.types import LOSS_TYPES
from skyrl.utils.checkpoint_mirror import (
    mirror_checkpoint_to_gcs,
    restore_checkpoint_from_gcs,
)
from skyrl.utils.storage import download_and_unpack, pack_and_upload

ADAM = types.AdamParams(learning_rate=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
SEEDS = (11, 12, 13)
RANK = 2
LORA = dict(rank=RANK, alpha=2.0)
ENV_KEYS = (
    "TUNIX_MAX_RESIDENT_MODELS",
    "TUNIX_SAMPLER_STATES_KEEP",
    "TUNIX_SAMPLER_PUBLISH",
    "TUNIX_GRADIENT_PROBE_DIR",
    "TUNIX_REPLAY_DIAGNOSTICS",
    "TUNIX_BACKWARD_WARMUP",
    "TUNIX_SEQ_BUCKETS",
)
METHODS = {
    "create_model",
    "delete_model",
    "has_model",
    "_init_lora_state",
    "_template_key",
    "_pass_lora_state",
    "_build_model_pass_fns_nnx",
    "_flce_target_logprobs",
    "_loss_from_logits",
    "_model_pass",
    "forward_backward",
    "_round_seq_len",
    "_build_loss_fn_config",
    "_positions_and_masks",
    "_row_shard",
    "_shard_batch_arrays",
    "_micro_batch_size",
    "_jit_timing_context",
    "optim_step",
    "save_checkpoint",
    "load_checkpoint",
    "_read_checkpoint_archive",
    "_mirror_checkpoint",
    "_global_numpy",
    "_flat_numpy",
    "_checkpoint_layouts",
    "_state_from_flat",
    "_write_npz",
    "_read_npz",
    "save_sampler_checkpoint",
    "_peft_adapter_tar_bytes",
    "_sample_vllm",
}


def production_backend_class():
    """TunixBackend's own methods, ModelSlot and module constants, without the model-loading constructor."""
    module = ast.parse(Path("skyrl/backends/tunix_backend.py").read_text())
    original = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TunixBackend")
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert {n.name for n in methods} == METHODS
    constants = [
        n
        for n in module.body
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Constant)
        and all(isinstance(t, ast.Name) and t.id.startswith("_") for t in n.targets)
    ]
    helpers = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_keystr_map"]
    slot = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "ModelSlot")
    cls = ast.ClassDef(name="Backend", bases=[], keywords=[], body=methods, decorator_list=[])
    tree = ast.Module(body=[*constants, *helpers, slot, cls], type_ignores=[])
    scope = dict(
        jax=jax,
        jnp=jnp,
        np=np,
        nnx=nnx,
        optax=optax,
        types=types,
        os=os,
        gc=gc,
        json=json,
        time=time,
        lora_mix=lora_mix,
        dataclass=dataclass,
        field=field,
        Any=Any,
        Callable=Callable,
        AnyPath=Path,
        Path=Path,
        logger=logging.getLogger(__name__),
        contextmanager=contextmanager,
        multihost_utils=multihost_utils,
        LOSS_FUNCTIONS=LOSS_FUNCTIONS,
        LOSS_TYPES=LOSS_TYPES,
        LossFnConfig=LossFnConfig,
        render_model_input=render_model_input,
        pad_batch=pad_batch,
        pad_to_fsdp=pad_to_fsdp,
        pack_and_upload=pack_and_upload,
        download_and_unpack=download_and_unpack,
        mirror_checkpoint_to_gcs=mirror_checkpoint_to_gcs,
        restore_checkpoint_from_gcs=restore_checkpoint_from_gcs,
        _jitted_global_norm=jax.jit(optax.global_norm),
    )
    exec(compile(ast.fix_missing_locations(tree), "production_tunix_backend", "exec"), scope)
    return scope["Backend"]


class Tiny(nnx.Module):
    """A frozen base (embedding) with one LoRA pair applied in two layers."""

    def __init__(self, sharding):
        def place(x):
            return jax.device_put(x, sharding)

        self.embedding = nnx.Param(place(jnp.arange(32, dtype=jnp.float32).reshape(8, 4) / 32))
        self.kernel_lora_a = nnx.LoRAParam(place(jnp.zeros((4, RANK))))
        self.kernel_lora_b = nnx.LoRAParam(place(jnp.zeros((RANK, 4))))

    def __call__(self, ids, positions, cache, mask, skip_lm_head=True):
        x = self.embedding[ids]
        for _ in range(2):
            x = jnp.tanh(x + x @ self.kernel_lora_a[...] @ self.kernel_lora_b[...])
        self.sow(nnx.Intermediate, "hidden_states", x)
        return x, None

    def logits_from_hidden(self, hidden):
        return hidden @ self.embedding[...].T


def fake_peft_export(slot, out_dir, flat_lora=None):
    """Stand-in for the model-specific HF key mapping: the adapter's own tensors, by name."""
    import safetensors.numpy as st_numpy

    st_numpy.save_file(
        {k: np.ascontiguousarray(v) for k, v in flat_lora.items()}, str(Path(out_dir) / "adapter_model.safetensors")
    )
    (Path(out_dir) / "adapter_config.json").write_text(json.dumps({"r": slot.lora_config.rank}))


@pytest.fixture()
def backend(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    devices = np.array(jax.devices()).reshape(-1, 1)
    monkeypatch.setenv("TUNIX_ROW_SHARD", str(devices.shape[0]))
    monkeypatch.setenv("TUNIX_UNIFORM_SEQ_LEN", "128")
    monkeypatch.setenv("TUNIX_MINIMAL_FB_OUTPUT", "0")
    mesh = Mesh(devices, ("fsdp", "tensor"))
    model = Tiny(NamedSharding(mesh, P()))
    backend = production_backend_class()()
    backend.config = SimpleNamespace(
        enforce_eager=False,
        flce_tile_size=32,
        train_token_budget=256,
        train_micro_batch_size=2,
        stacked_lora_verify=False,
        max_lora_rank=RANK,
        independent_lora_init=True,
        free_base_state_after_template=True,
        checkpoint_mirror_gcs="",
        vllm_lora_upload_endpoint="",
    )
    backend._mesh = mesh
    backend._with_oom_recovery = lambda fn, label: fn()
    backend._log_hbm = lambda tag, full=False: None
    backend._export_peft_adapter = fake_peft_export
    backend.metrics = SimpleNamespace(train_seq_len_jit_times={})
    backend.vllm_client = None
    backend.base_state = None
    backend.models = {}
    forward_backward_fn, forward_fn = backend._build_model_pass_fns_nnx()
    template = SimpleNamespace(
        model=model,
        kind="maxtext",
        lora_shape=nnx.state(model, nnx.LoRAParam),
        forward_backward_fn=forward_backward_fn,
        forward_fn=forward_fn,
    )
    key = backend._template_key(types.LoraConfig(seed=0, **LORA))
    backend.templates = {key: template}
    backend._get_template = lambda lora_config: template
    backend.template = template
    return backend


def tokens_for(seed: int, shift: int = 0) -> list[int]:
    return [(seed * 3 + shift + 5 * i) % 8 for i in range(4)]


def request(rows) -> types.ForwardBackwardInput:
    """One forward_backward request; advantages differ per row so the rows' gradients do not cancel."""
    return types.ForwardBackwardInput(
        data=[
            types.Datum(
                model_input=types.ModelInput(chunks=[types.EncodedTextChunk(tokens=row)]),
                loss_fn_inputs=types.LossFnInputs(
                    target_tokens=types.TensorData(data=[(t + 1) % 8 for t in row]),
                    weights=types.TensorData(data=[1.0] * len(row)),
                    advantages=types.TensorData(data=[1.0 + 0.5 * (sum(row) % 3)] * len(row)),
                    logprobs=types.TensorData(data=[-2.0] * len(row)),
                ),
            )
            for row in rows
        ],
        loss_fn="importance_sampling",
    )


def forward_backward(backend, requests: dict[str, tuple[str, list]]):
    """requests: request id -> (model id, token rows). One engine batch, as the engine hands it to the backend."""
    prepared = prepare_model_pass_batch({rid: (model_id, request(rows)) for rid, (model_id, rows) in requests.items()})
    return backend.forward_backward(prepared)


def logprobs(output, request_id: str) -> list[np.ndarray]:
    return [np.asarray(o["logprobs"]["data"], dtype=np.float32) for o in output[request_id].loss_fn_outputs]


def adapter_state(backend, model_id) -> dict[str, np.ndarray]:
    """Weights and optimizer state (Adam moments, step count) of one resident adapter."""
    slot = backend.models[model_id]
    flat = {f"lora/{k}": v for k, v in backend._flat_numpy(slot.lora_state).items()}
    flat.update({f"opt/{k}": v for k, v in backend._flat_numpy(nnx.state(slot.optimizer)).items()})
    return flat


def assert_identical(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> None:
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def differs(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    return any(not np.array_equal(left[k], right[k]) for k in left if k.startswith("lora/"))


def optim_step(backend, model_id):
    return backend.optim_step(model_id, types.OptimStepInput(adam_params=ADAM))


@pytest.fixture()
def step12_states(backend, tmp_path):
    """Per seed: a training checkpoint with a non-trivial optimizer state, as a seed run leaves at step 12."""
    paths = {}
    for seed in SEEDS:
        source = f"model_seed{seed}"
        backend.create_model(source, types.LoraConfig(seed=seed, **LORA))
        for shift in (0, 1):
            forward_backward(backend, {"r": (source, [tokens_for(seed, shift), tokens_for(seed, shift + 3)])})
            optim_step(backend, source)
        paths[seed] = tmp_path / "seed-runs" / source / "000012.tar.gz"
        backend.save_checkpoint(paths[seed], source)
        backend.delete_model(source)
    assert backend.models == {}
    return paths


def update_requests(seed: int):
    """The forward_backward requests of one update of one adapter (two requests, three rows)."""
    return [[tokens_for(seed, 20), tokens_for(seed, 21)], [tokens_for(seed, 22)]]


def train_alone(backend, state_path, seed: int):
    """One update on a trainer that holds only this adapter: (state after, logprobs per row)."""
    assert backend.models == {}
    name = f"alone_{seed}"
    backend.create_model(name, types.LoraConfig(seed=0, **LORA))
    backend.load_checkpoint(state_path, name)
    rows_logprobs = []
    for rows in update_requests(seed):
        rows_logprobs.extend(logprobs(forward_backward(backend, {"r": (name, rows)}), "r"))
    optim_step(backend, name)
    result = adapter_state(backend, name), rows_logprobs
    backend.delete_model(name)
    return result


def load_all(backend, step12_states) -> dict[int, str]:
    names = {}
    for seed in SEEDS:
        names[seed] = f"adapter_{seed}"
        backend.create_model(names[seed], types.LoraConfig(seed=0, **LORA))
        backend.load_checkpoint(step12_states[seed], names[seed])
    return names


def test_loaded_adapters_are_distinct_and_keep_their_optimizer_state(backend, step12_states):
    names = load_all(backend, step12_states)
    states = {seed: adapter_state(backend, names[seed]) for seed in SEEDS}
    assert differs(states[SEEDS[0]], states[SEEDS[1]]) and differs(states[SEEDS[1]], states[SEEDS[2]])
    for state in states.values():
        moments = [v for k, v in state.items() if k.startswith("opt/") and v.ndim >= 2]
        assert moments and all(np.abs(m).max() > 0 for m in moments), "Adam moments must come from the checkpoint"


def test_interleaved_updates_match_a_single_adapter_trainer_bit_for_bit(backend, step12_states):
    reference = {seed: train_alone(backend, step12_states[seed], seed) for seed in SEEDS}

    names = load_all(backend, step12_states)
    a, b, c = SEEDS
    got: dict[int, list[np.ndarray]] = {seed: [] for seed in SEEDS}

    def fb(seed, index):
        out = forward_backward(backend, {"r": (names[seed], update_requests(seed)[index])})
        got[seed].extend(logprobs(out, "r"))

    # Requests of the three adapters interleave. Every optimizer step runs
    # right after ANOTHER adapter's pass or step, so the shared model holds a
    # different adapter's weights when the step starts.
    fb(a, 0)
    fb(b, 0)
    fb(c, 0)
    fb(b, 1)
    fb(a, 1)
    optim_step(backend, names[b])
    fb(c, 1)
    optim_step(backend, names[a])
    optim_step(backend, names[c])

    for seed in SEEDS:
        expected_state, expected_logprobs = reference[seed]
        assert differs(
            expected_state, adapter_state_from_checkpoint(backend, step12_states[seed])
        ), "the update moved it"
        assert_identical(adapter_state(backend, names[seed]), expected_state)
        assert len(got[seed]) == len(expected_logprobs) == 3
        for mine, alone in zip(got[seed], expected_logprobs, strict=True):
            np.testing.assert_array_equal(mine, alone)


def adapter_state_from_checkpoint(backend, path) -> dict[str, np.ndarray]:
    payload = backend._read_checkpoint_archive(path)
    return {f"lora/{k}": v for k, v in payload["lora_weights"].items()}


def test_one_engine_batch_with_requests_of_several_adapters_matches_separate_batches(backend, step12_states):
    a, b, _ = SEEDS
    rows = {seed: [tokens_for(seed, 30), tokens_for(seed, 31)] for seed in (a, b)}
    alone = {}
    for seed in (a, b):
        name = f"alone_{seed}"
        backend.create_model(name, types.LoraConfig(seed=0, **LORA))
        backend.load_checkpoint(step12_states[seed], name)
        out = forward_backward(backend, {"r": (name, rows[seed])})
        optim_step(backend, name)
        alone[seed] = adapter_state(backend, name), logprobs(out, "r")
        backend.delete_model(name)

    names = load_all(backend, step12_states)
    # The engine hands every pending forward_backward, of all models, to the backend in one call.
    out = forward_backward(backend, {"ra": (names[a], rows[a]), "rb": (names[b], rows[b])})
    for seed, rid in ((a, "ra"), (b, "rb")):
        assert backend.models[names[seed]].accum_count == 2
        optim_step(backend, names[seed])
        assert_identical(adapter_state(backend, names[seed]), alone[seed][0])
        for mine, expected in zip(logprobs(out, rid), alone[seed][1], strict=True):
            np.testing.assert_array_equal(mine, expected)


def test_training_one_adapter_leaves_the_others_and_the_base_untouched(backend, step12_states):
    names = load_all(backend, step12_states)
    a, b, c = SEEDS
    base_before = np.array(backend.template.model.embedding[...])
    # c holds a pending accumulator across a's whole update.
    forward_backward(backend, {"r": (names[c], [tokens_for(c, 40)])})
    pending = backend._flat_numpy(backend.models[names[c]].accum_grads)
    assert any(np.abs(v).max() > 0 for v in pending.values())
    before = {seed: adapter_state(backend, names[seed]) for seed in SEEDS}

    forward_backward(backend, {"r": (names[a], [tokens_for(a, 41), tokens_for(a, 42)])})
    # A pass of b puts b's weights in the shared model just before a's step.
    forward_backward(backend, {"r": (names[b], [tokens_for(b, 43)])})
    backend.models[names[b]].accum_grads, backend.models[names[b]].accum_count = None, 0
    optim_step(backend, names[a])

    assert differs(adapter_state(backend, names[a]), before[a])
    for seed in (b, c):
        assert_identical(adapter_state(backend, names[seed]), before[seed])
    assert backend.models[names[c]].accum_count == 1 and backend.models[names[b]].accum_count == 0
    assert_identical(backend._flat_numpy(backend.models[names[c]].accum_grads), pending)
    np.testing.assert_array_equal(np.array(backend.template.model.embedding[...]), base_before)


def test_each_adapter_checkpoints_and_resumes_on_its_own(backend, step12_states, tmp_path):
    names = load_all(backend, step12_states)
    a, b, c = SEEDS

    def update(model_id, seed, shift):
        forward_backward(backend, {"r": (model_id, [tokens_for(seed, shift)])})
        optim_step(backend, model_id)

    update(names[b], b, 50)
    saved_path = tmp_path / "ckpt" / names[b] / "000013.tar.gz"
    backend.save_checkpoint(saved_path, names[b])
    saved = adapter_state(backend, names[b])
    update(names[b], b, 51)
    continued = adapter_state(backend, names[b])
    assert differs(continued, saved)
    update(names[a], a, 52)
    # c is mid-update when b is restored.
    forward_backward(backend, {"r": (names[c], [tokens_for(c, 53)])})
    others = {seed: adapter_state(backend, names[seed]) for seed in (a, c)}

    backend.load_checkpoint(saved_path, names[b])
    assert_identical(adapter_state(backend, names[b]), saved)
    for seed in (a, c):
        assert_identical(adapter_state(backend, names[seed]), others[seed])
    assert backend.models[names[c]].accum_count == 1
    update(names[b], b, 51)
    assert_identical(adapter_state(backend, names[b]), continued)

    # After a trainer restart the state resumes under a new model id.
    backend.delete_model(names[b])
    backend.create_model("adapter_b_restarted", types.LoraConfig(seed=0, **LORA))
    backend.load_checkpoint(saved_path, "adapter_b_restarted")
    assert_identical(adapter_state(backend, "adapter_b_restarted"), saved)
    update("adapter_b_restarted", b, 51)
    assert_identical(adapter_state(backend, "adapter_b_restarted"), continued)


def tar_members(data: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


def test_export_mode_writes_each_adapter_and_pushes_nothing(backend, step12_states, tmp_path, monkeypatch):
    names = load_all(backend, step12_states)
    a, b, _ = SEEDS
    backend.vllm_client = MagicMock()
    backend.config.vllm_lora_upload_endpoint = "/skyrl/v1/upload_lora_adapter"

    # Default mode pushes to the configured server and writes no export.
    pushed_dir = tmp_path / "push" / names[a] / "sampler_weights"
    backend.save_sampler_checkpoint(pushed_dir / "000013.tar.gz", names[a], persist=True)
    (model_id, checkpoint_id, pushed_bytes), _ = backend.vllm_client.push_adapter.call_args
    assert (model_id, checkpoint_id) == (names[a], "000013")
    assert sorted(p.name for p in pushed_dir.iterdir()) == ["000013.tar.gz"]
    backend.vllm_client.reset_mock()

    monkeypatch.setenv("TUNIX_SAMPLER_PUBLISH", "export")
    exported = {}
    for seed in (a, b):
        out_dir = tmp_path / "export" / names[seed] / "sampler_weights"
        backend.save_sampler_checkpoint(out_dir / "000013.tar.gz", names[seed], persist=True)
        assert sorted(p.name for p in out_dir.iterdir()) == ["000013.peft.tar", "000013.tar.gz"]
        exported[seed] = tar_members((out_dir / "000013.peft.tar").read_bytes())
    assert backend.vllm_client.mock_calls == []
    assert sorted(exported[a]) == ["adapter_config.json", "adapter_model.safetensors"]
    assert exported[a] == tar_members(pushed_bytes), "the export is the adapter push mode sends"
    assert exported[a]["adapter_model.safetensors"] != exported[b]["adapter_model.safetensors"]

    with pytest.raises(ValueError, match="not served by the trainer"):
        backend._sample_vllm(
            types.PreparedSampleBatch(
                all_model_inputs=[types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2])])],
                all_sampling_params=[types.SamplingParams(seed=0, temperature=0.0, max_tokens=2)],
                all_model_ids=[names[a]],
                all_checkpoint_ids=["000013"],
                all_checkpoint_paths=["unused"],
                all_session_ids=[None],
                needs_prompt_logprobs=False,
                request_batch_slices=[("r0", names[a], 0, 1, False)],
            )
        )
    assert backend.vllm_client.mock_calls == []

    monkeypatch.setenv("TUNIX_SAMPLER_PUBLISH", "upload")
    with pytest.raises(ValueError, match="TUNIX_SAMPLER_PUBLISH"):
        backend.save_sampler_checkpoint(tmp_path / "bad" / "000014.tar.gz", names[a], persist=True)


def test_sampler_snapshots_are_capped_per_adapter(backend, step12_states, tmp_path, monkeypatch):
    names = load_all(backend, step12_states)
    a, b, _ = SEEDS
    for index in range(3):
        backend.save_sampler_checkpoint(tmp_path / "a" / f"all{index}.tar.gz", names[a], persist=False)
    assert list(backend.models[names[a]].sampler_lora_states) == ["all0", "all1", "all2"]

    monkeypatch.setenv("TUNIX_SAMPLER_STATES_KEEP", "1")
    for index in range(3):
        backend.save_sampler_checkpoint(tmp_path / "b" / f"cap{index}.tar.gz", names[b], persist=False)
    assert list(backend.models[names[b]].sampler_lora_states) == ["cap2"]
    assert backend.models[names[b]].loaded_sampler_checkpoint_id == "cap2"
    assert len(backend.models[names[a]].sampler_lora_states) == 3, "the cap applies to the adapter being saved"


def test_resident_limit_refuses_an_extra_adapter_until_one_is_unloaded(backend, step12_states, monkeypatch):
    monkeypatch.setenv("TUNIX_MAX_RESIDENT_MODELS", "3")
    names = load_all(backend, step12_states)
    with pytest.raises(ValueError, match="TUNIX_MAX_RESIDENT_MODELS=3"):
        backend.create_model("adapter_extra", types.LoraConfig(seed=0, **LORA))
    assert not backend.has_model("adapter_extra")
    before = adapter_state(backend, names[SEEDS[0]])

    backend.delete_model(names[SEEDS[2]])
    backend.create_model("adapter_extra", types.LoraConfig(seed=0, **LORA))
    assert sorted(backend.models) == sorted([names[SEEDS[0]], names[SEEDS[1]], "adapter_extra"])
    assert_identical(adapter_state(backend, names[SEEDS[0]]), before)

    monkeypatch.delenv("TUNIX_MAX_RESIDENT_MODELS")
    backend.create_model("adapter_unbounded", types.LoraConfig(seed=0, **LORA))
    assert len(backend.models) == 4


def test_deleting_an_adapter_drops_its_arrays(backend, step12_states, tmp_path):
    import weakref

    names = load_all(backend, step12_states)
    victim = names[SEEDS[1]]
    forward_backward(backend, {"r": (victim, [tokens_for(1, 60)])})
    backend.save_sampler_checkpoint(tmp_path / "s" / "000013.tar.gz", victim, persist=False)
    slot = backend.models[victim]
    watched = [
        weakref.ref(leaf)
        for tree in (slot.accum_grads, nnx.state(slot.optimizer))
        for leaf in jax.tree.leaves(tree)
        if isinstance(leaf, jax.Array)
    ]
    assert watched
    del slot
    backend.delete_model(victim)
    assert all(ref() is None for ref in watched)
    with pytest.raises(ValueError, match="not found"):
        backend.delete_model(victim)
