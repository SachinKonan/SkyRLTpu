"""TTD_ANSWER_CUE end to end on the on-prem native path: the client completer's forced_thinking_transition goes
through the SDK patch, the API server's request types and both forwarding routes, and the farm middleware injects
exactly the tokens the client masks (qwen / gemma / muse). The default cue stays byte-identical to the farm's
built-in default. CPU only."""
import asyncio
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_native_thinking_budget import existing_completers, api, budget  # noqa: F401  (fixture + farm modules)

ROOT = Path(__file__).resolve().parents[2]
PY_CUE = "Here is the final complete program:\n\n```python\n"
CPP_CUE = "Here is the final complete program:\n\n```cpp\n"
MODELS = ("qwen3.5-27b", "gemma4-31b", "muse-glimmer-30b")
CAP = 12


class ByteTokenizer:
    """Bytes are tokens 0..255, EOS is 256, and each model marker is one special token (as in the real
    tokenizers), so every marker and cue encodes and decodes exactly."""
    SPECIALS = ["<think>", "</think>", "<|channel>", "<channel|>", "<|eom|>", "<|start|>", "<|message|>"]
    eos_token_id = 256

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            hit = next((k for k, sp in enumerate(self.SPECIALS) if text.startswith(sp, i)), None)
            if hit is None:
                ids.extend(text[i].encode())
                i += 1
            else:
                ids.append(257 + hit)
                i += len(self.SPECIALS[hit])
        return ids

    def decode(self, ids):
        out, buf = [], bytearray()
        for i in ids:
            if i < 256:
                buf.append(i)
                continue
            out.append(buf.decode(errors="replace"))
            buf = bytearray()
            out.append(self.SPECIALS[i - 257] if i >= 257 else "")
        return "".join(out) + buf.decode(errors="replace")

    def get_vocab(self):
        return {str(i): i for i in range(len(self))}

    def batch_decode(self, batch, **kwargs):
        return [self.decode(ids) for ids in batch]

    def __len__(self):
        return 257 + len(self.SPECIALS)


def _farm_roundtrip(model, tokenizer, prompt, payload):
    """The farm: middleware request preparation, a generation that hits the budget, response annotation."""
    payload = json.loads(json.dumps(payload))
    spec, prompt_ids = api.prepare_request(payload, tokenizer, 4096, thinking_format=model)
    tokens = list(b"r" * CAP) + list(spec.transition) + list(b"int main(){}\n```")
    choice = dict(token_ids=tokens, logprobs=dict(token_logprobs=[-0.5] * len(tokens)))
    api.annotate_response(dict(choices=[choice]), spec, prompt_ids)
    choice["logprobs"]["token_logprobs"] = [lp if m else 0.0 for lp, m in
                                            zip(choice["logprobs"]["token_logprobs"], choice["loss_mask"])]
    return choice


def _client(existing_completers, model, sent):
    cls = existing_completers[model]
    p = cls()
    p.tokenizer, p.phase1_max_tokens, p.context_window = ByteTokenizer(), 4096, 4096
    p.context_buffer, p.min_think_tokens, p.temperature = 50, 0, 1.0
    start = api.FORMATS[model][0]
    prompt = list(b"user: write it\n") + ByteTokenizer().encode(start)

    async def sample_async(prompt, num_samples, sampling_params):
        payload = dict(prompt=prompt.to_ints(), n=num_samples, max_tokens=sampling_params.max_tokens,
                       thinking_token_budget=sampling_params.thinking_token_budget)
        if getattr(sampling_params, "forced_thinking_transition", None) is not None:
            payload["forced_thinking_transition"] = sampling_params.forced_thinking_transition
        sent.append(payload)
        choice = _farm_roundtrip(model, ByteTokenizer(), prompt, payload)
        seq = SimpleNamespace(tokens=choice["token_ids"], logprobs=choice["logprobs"]["token_logprobs"],
                              loss_mask=choice["loss_mask"], thinking_budget=choice["thinking_budget"])
        return SimpleNamespace(sequences=[seq] * num_samples)

    p.sampling_client = SimpleNamespace(sample_async=sample_async)
    return p, SimpleNamespace(length=len(prompt), to_ints=lambda: prompt)


@pytest.fixture
def native_env(monkeypatch):
    monkeypatch.setenv("TTD_NATIVE_THINKING_BUDGET", "1")
    monkeypatch.setenv("TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE", "0")
    monkeypatch.setenv("TTD_FIXED_THINK_TOKENS", str(CAP))
    monkeypatch.setenv("TTD_FIXED_TOTAL_TOKENS", "600")
    monkeypatch.delenv("TTD_ANSWER_CUE", raising=False)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("cue", [None, CPP_CUE])
def test_client_and_farm_agree_on_the_transition(existing_completers, native_env, monkeypatch, model, cue):
    if cue:
        monkeypatch.setenv("TTD_ANSWER_CUE", cue.replace("\n", r"\n"))   # env form, escapes decoded
    sent = []
    p, model_input = _client(existing_completers, model, sent)
    out = asyncio.run(p.sample_group(model_input, ["STOP"], 2))
    expected = api.FORMATS[model][2] if cue is None else api.FORMATS[model][2].replace(PY_CUE, CPP_CUE)
    assert sent[0]["forced_thinking_transition"] == expected
    n = len(ByteTokenizer().encode(expected))
    assert out[0].maybe_mask == [1.0] * CAP + [0.0] * n + [1.0] * (len(out[0].tokens) - CAP - n)
    forced = ByteTokenizer().decode([t for t, m in zip(out[0].tokens, out[0].maybe_mask) if not m])
    assert forced == expected and (("```cpp" in forced) == bool(cue))


@pytest.mark.parametrize("model", MODELS)
def test_farm_default_without_field_fails_a_cpp_client_loudly(existing_completers, native_env, monkeypatch, model):
    monkeypatch.setenv("TTD_ANSWER_CUE", CPP_CUE)
    sent = []
    p, model_input = _client(existing_completers, model, sent)
    inner = p.sampling_client.sample_async

    async def dropping(prompt, num_samples, sampling_params):   # a server hop that forgets the field
        return await inner(prompt, num_samples, SimpleNamespace(
            **{k: v for k, v in vars(sampling_params).items() if k != "forced_thinking_transition"}))

    p.sampling_client = SimpleNamespace(sample_async=dropping)
    with pytest.raises(Exception, match="transition differs"):
        asyncio.run(p.sample_group(model_input, ["STOP"], 1))


def test_api_types_and_replay_carry_the_transition():
    from skyrl.tinker import api as tinker_api
    from skyrl.tinker.dispatch import replay_request_from_sample_input
    from skyrl.tinker import types
    params = tinker_api.SamplingParams(max_tokens=64, thinking_token_budget=8,
                                       forced_thinking_transition="</think>" + CPP_CUE).to_types()
    assert params.forced_thinking_transition == "</think>" + CPP_CUE
    assert tinker_api.SamplingParams(max_tokens=64).to_types().forced_thinking_transition is None
    sample = types.SampleInput.model_validate_json(types.SampleInput(
        base_model="m", prompt=types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2])]),
        sampling_params=params, num_samples=1, checkpoint_id="", prompt_logprobs=False).model_dump_json())
    replay = replay_request_from_sample_input(sample)
    assert replay.sampling_params.forced_thinking_transition == "</think>" + CPP_CUE


@pytest.mark.parametrize("route", ["external", "skyrl_train"])
@pytest.mark.parametrize("transition", [None, "\n</think>\n\n" + CPP_CUE])
def test_both_forwarding_routes_send_the_field(route, transition):
    import httpx
    from test_native_external_transport import forwarding_method, types
    params = SimpleNamespace(thinking_token_budget=2, forced_thinking_transition=transition, max_tokens=100,
                             temperature=1.0, top_p=1.0, top_k=-1, seed=None, stop=None)
    request = SimpleNamespace(prompt=SimpleNamespace(to_types=lambda: None), sampling_params=params, num_samples=1,
                              prompt_logprobs=False, sampling_session_id="s", seq_id=1)
    seen = []

    def engine(req):
        seen.append(json.loads(req.content))
        tokens = [7, 7, 11, 8]
        return httpx.Response(200, json={"choices": [dict(
            token_ids=tokens, finish_reason="stop", logprobs=dict(token_logprobs=[-1.0, -1.0, 0.0, -1.0]),
            loss_mask=[1.0, 1.0, 0.0, 1.0], forced_token_positions=[2],
            thinking_budget=dict(enforced=True, forced=True, budget_basis="phase1_generated_tokens",
                                 counted_phase1_tokens=2))]})

    async def run():
        async with httpx.AsyncClient(base_url="http://engine/v1", transport=httpx.MockTransport(engine)) as client:
            owner = SimpleNamespace(allow_prompt_logprobs=False, _http_client=client)
            method = forwarding_method(route)
            if route == "external":
                await method(owner, request, "model", "checkpoint", client, base_model="base-model")
            else:
                await method(owner, "http://engine", request, "model", base_model="base-model")
    asyncio.run(run())
    assert seen[0].get("forced_thinking_transition") == transition
    assert ("forced_thinking_transition" in seen[0]) == (transition is not None)


def test_vllm_sampling_payload_sends_the_field():
    src = (ROOT / "skyrl/backends/vllm_sampling.py").read_text()
    assert 'payload["forced_thinking_transition"] = transition' in src


def _load_native_sdk():
    spec = importlib.util.spec_from_file_location("native_sdk_test", ROOT / "tpu/swarm/ray_train/native_sdk.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sdk_patch_adds_field_and_upgrades_previously_patched_sdks(tmp_path):
    sdk = _load_native_sdk()
    try:
        import tinker
        import importlib.metadata
        if importlib.metadata.version("tinker") != "0.22.7":
            pytest.skip("pinned tinker 0.22.7 not installed")
    except ImportError:
        pytest.skip("tinker not installed")
    for previous in (False, True):
        root = tmp_path / f"tinker-{previous}"
        shutil.copytree(Path(tinker.__file__).parent, root)
        name = "types/_pydantic_types/sampling_params.py"
        text = (root / name).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != sdk.PATCHES[name]["before"]:
            pytest.skip("installed tinker is already patched; need the pristine 0.22.7 source")
        if previous:
            (root / name).write_text(text.replace(sdk.PATCHES[name]["old"], sdk.PATCHES[name]["upgrade"]["old"], 1))
        sdk.install(root)
        sdk.install(root)   # idempotent
        patched = (root / name).read_text()
        assert hashlib.sha256(patched.encode()).hexdigest() == sdk.PATCHES[name]["after"]
        assert "forced_thinking_transition: Optional[str] = None" in patched
