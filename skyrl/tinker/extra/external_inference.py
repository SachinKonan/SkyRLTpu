import asyncio
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from cloudpathlib import AnyPath

from skyrl.backends.renderer import render_model_input
from skyrl.backends.native_completion import validate_choice
from skyrl.tinker import types
from skyrl.tinker.config import EngineConfig
from skyrl.tinker.db_models import RequestStatus
from skyrl.tinker.dispatch import complete_external_future, format_exception
from skyrl.utils.log import logger
from skyrl.utils.storage import download_and_unpack

if TYPE_CHECKING:
    from skyrl.tinker.api import SampleRequest


def _is_retryable_external_error(exc: Exception) -> bool:
    """Return whether another inference engine may serve this request."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status >= 500 or status in {404, 408, 409, 425, 429}
    return False


def _extract_checkpoint_sync(checkpoint_path: AnyPath, target_dir: Path) -> None:
    """Extract a LoRA checkpoint to disk for vLLM to load.

    This is a blocking operation (filesystem/network I/O) and should be called
    via asyncio.to_thread() to avoid blocking the event loop.
    """
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    if target_dir.exists():
        return

    # The unpack tempdir usually lives on a different filesystem than the
    # lora dir (e.g. /tmp vs a GCS FUSE mount), so a direct rename raises
    # EXDEV. Copy into a same-directory staging path, then rename in place.
    staging = target_dir.parent / f".{target_dir.name}.staging-{os.getpid()}-{os.urandom(4).hex()}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with download_and_unpack(checkpoint_path) as extracted_path:
            shutil.copytree(extracted_path, staging)
        try:
            staging.rename(target_dir)
        except (FileExistsError, OSError):
            # Another process won the race and created target_dir.
            if not target_dir.exists():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class ExternalInferenceClient:
    """Client for calling external inference engines (e.g., vLLM)."""

    def __init__(self, engine_config: EngineConfig, db_engine):
        # external_inference_url may be a comma-separated list of engine URLs
        # (e.g. three colocated vLLM hosts). Requests round-robin across them at
        # group granularity: one sample request (n=group_size) goes to one
        # engine, so a group keeps prefix-cache locality while groups spread
        # across engines to balance load.
        raw_urls = str(engine_config.external_inference_url).split(",")
        self.base_urls = [f"{u.strip().rstrip('/')}/v1" for u in raw_urls if u.strip()]
        # Back-compat single-URL attribute (first engine).
        self.base_url = self.base_urls[0]
        self._rr_counter = 0
        self.api_key = engine_config.external_inference_api_key
        self.request_timeout_sec = engine_config.external_inference_timeout_sec
        self.allow_prompt_logprobs = engine_config.external_inference_prompt_logprobs
        self.checkpoints_base = engine_config.checkpoints_base
        self.lora_base_dir = engine_config.external_inference_lora_base
        self.db_engine = db_engine
        # Adapter names already available on each engine. A sampler checkpoint
        # can be pushed directly to every vLLM server by the trainer, so do not
        # assume the API host must also be able to read the trainer-local path.
        self._available_adapters: set[tuple[str, str]] = set()
        self._adapter_locks: dict[tuple[str, str], asyncio.Lock] = {}

    def _invalidate_engine_state(self, base_url: str) -> None:
        """Forget adapter state cached for an engine that may have restarted."""
        normalized_url = base_url.rstrip("/")
        self._available_adapters = {
            engine_key
            for engine_key in getattr(self, "_available_adapters", set())
            if engine_key[0].rstrip("/") != normalized_url
        }

    @staticmethod
    async def _adapter_is_loaded(http_client: httpx.AsyncClient, model_name: str) -> bool:
        try:
            response = await http_client.get("/models")
            response.raise_for_status()
            return any(model.get("id") == model_name for model in response.json().get("data", []))
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def _ensure_adapter_available(
        self,
        http_client: httpx.AsyncClient,
        model_name: str,
        checkpoint_path: AnyPath,
        target_dir: Path,
    ) -> None:
        engine_key = (str(http_client.base_url), model_name)
        if engine_key in self._available_adapters:
            return

        async with self._adapter_locks.setdefault(engine_key, asyncio.Lock()):
            if engine_key in self._available_adapters:
                return
            if await self._adapter_is_loaded(http_client, model_name):
                logger.info("LoRA adapter %s is already loaded on %s", model_name, http_client.base_url)
            else:
                await asyncio.to_thread(_extract_checkpoint_sync, checkpoint_path, target_dir)
            self._available_adapters.add(engine_key)

    async def call_and_store_result(
        self,
        request_id: int,
        sample_req,
        model_id: str,
        checkpoint_id: str,
        *,
        base_model: str | None = None,
    ):
        """Background task to call external engine and store result in database."""
        # Pick the next engine round-robin. Runs on the single API event loop,
        # so the read-increment is atomic w.r.t. other requests (no lock needed).
        base_url = self.base_urls[self._rr_counter % len(self.base_urls)]
        self._rr_counter += 1
        try:
            async with httpx.AsyncClient(
                base_url=base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=httpx.Timeout(self.request_timeout_sec, connect=10.0),
            ) as http_client:
                result = await self._forward_to_engine(
                    sample_req, model_id, checkpoint_id, http_client, base_model=base_model
                )
            result_data = result.model_dump()
            status = RequestStatus.COMPLETED
        except Exception as e:
            logger.exception("External engine error (request_id=%s, engine=%s)", request_id, base_url)
            if _is_retryable_external_error(e):
                # A restarted vLLM process has lost its loaded-adapter state.
                # Leave the database row PENDING so ExternalDispatcher can
                # retry it on the next round-robin engine.
                self._invalidate_engine_state(base_url)
                raise
            # format_exception, not str(e): httpx timeouts stringify to "".
            result_data = {"error": format_exception(e), "status": "failed"}
            status = RequestStatus.FAILED

        # The terminal write used to sit outside any try/except and used a
        # read-modify-write on the ORM object. Both were load-bearing bugs: a
        # pool timeout or 'database is locked' here killed the task with the
        # sample result already in hand, and the row stayed PENDING forever with
        # nothing to re-dispatch it. complete_external_future retries, is
        # conditional on the row still being PENDING (so a re-dispatched request
        # can never be completed twice), and leaves the row PENDING for the
        # watchdog if it truly cannot write.
        await complete_external_future(self.db_engine, request_id, result_data, status)

    async def _forward_to_engine(
        self,
        request: "SampleRequest",
        model_id: str,
        checkpoint_id: str,
        http_client: httpx.AsyncClient,
        *,
        base_model: str | None = None,
    ) -> types.SampleOutput:
        """Forward request to vLLM with dynamic LoRA loading.

        Extracts the checkpoint to the configured external_inference_lora_base and references it by a model name
        that vLLM can dynamically load via the lora_filesystem_resolver plugin.

        For base model sampling (no LoRA), the request is sent directly using the base model name.
        """
        model_input = request.prompt.to_types()
        prompt_tokens = render_model_input([model_input])[0].prompt_ids

        if base_model:
            # Base model sampling: use the model name directly, no LoRA checkpoint needed
            model_name = base_model
        else:
            # LoRA sampling: extract checkpoint and reference it by name for dynamic loading
            model_name = f"{model_id}_{checkpoint_id}"
            checkpoint_path = self.checkpoints_base / model_id / "sampler_weights" / f"{checkpoint_id}.tar.gz"
            target_dir = self.lora_base_dir / model_name

            await self._ensure_adapter_available(http_client, model_name, checkpoint_path, target_dir)

        payload = {
            "model": model_name,
            "prompt": prompt_tokens,
            "n": request.num_samples,
            # No per-request seed: the vLLM TPU (tpu-inference) backend rejects
            # it with "JAX does not support per-request seed".
            "max_tokens": request.sampling_params.max_tokens,
            "temperature": request.sampling_params.temperature,
            "top_p": request.sampling_params.top_p,
            "top_k": request.sampling_params.top_k,
            "logprobs": True,
            "stream": False,
            "return_token_ids": True,
        }
        native_budget = getattr(request.sampling_params, "thinking_token_budget", None)
        if native_budget is not None:
            payload["thinking_token_budget"] = native_budget
            # The client's forced close + answer cue (TTD_ANSWER_CUE); absent = the farm's default (Python) cue.
            transition = getattr(request.sampling_params, "forced_thinking_transition", None)
            if transition is not None:
                payload["forced_thinking_transition"] = transition
        # Forward stop conditions (previously dropped: clients only stopped on
        # the model's EOS). Ints are token ids, strings are text stops.
        if request.sampling_params.stop:
            stops = list(request.sampling_params.stop)
            if all(isinstance(s, int) for s in stops):
                payload["stop_token_ids"] = stops
            else:
                payload["stop"] = stops
        # See EngineConfig.external_inference_prompt_logprobs: the vLLM TPU
        # backend dies on this parameter, so it is opt-in.
        want_prompt_logprobs = bool(request.prompt_logprobs) and self.allow_prompt_logprobs
        if want_prompt_logprobs:
            payload["prompt_logprobs"] = 1

        # Pass X-Session-ID for deterministic routing
        headers = {}
        session_id = types.make_routing_session_id(request.sampling_session_id, request.seq_id)
        if session_id is not None:
            headers["X-Session-ID"] = session_id

        response = await http_client.post("/completions", json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()

        sequences = []
        for choice in result["choices"]:
            if native_budget is not None:
                validate_choice(choice, native_budget, request.sampling_params.max_tokens)
            lp = choice["logprobs"]
            sequences.append(
                types.GeneratedSequence(
                    tokens=choice["token_ids"],
                    logprobs=lp["token_logprobs"],
                    stop_reason=choice["finish_reason"],
                    loss_mask=choice.get("loss_mask"),
                    thinking_budget=choice.get("thinking_budget"),
                    served_by=choice.get("served_by"),
                )
            )

        prompt_lps: list[float] | None = None
        if want_prompt_logprobs:
            from skyrl.backends.vllm_sampling import VllmSamplingClient

            prompt_lps = VllmSamplingClient._prompt_logprobs_from_response(result, prompt_tokens)
        return types.SampleOutput(sequences=sequences, prompt_logprobs=prompt_lps if prompt_lps is not None else [])
