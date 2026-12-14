"""LLM access: two backends (OpenAI-compatible HTTP server, Claude API) behind a response cache.

Every response is stored in ``data/llm_cache/<model>.jsonl`` under a hash of everything that can
change it (model, sampling settings, system prompt, messages, schema). Experiments run in
``cache_only`` mode: they replay recorded responses and stop on a missing one, so an unreachable
server can never be mistaken for a model failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import LLMParams, resolve

CACHE_DIR = "data/llm_cache"
Message = dict[str, str]


class LLMError(RuntimeError):
    """The LLM could not be reached or returned no usable text."""


class CacheMiss(RuntimeError):
    """``cache_only`` mode was asked for a request that has not been recorded."""


@dataclass(frozen=True)
class LLMResponse:
    """Raw text of one call plus bookkeeping."""

    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    stop: str = ""


class Backend(Protocol):
    """One LLM call with a required JSON schema."""

    def complete(self, system: str, messages: list[Message], schema: dict) -> LLMResponse:
        """Return the raw response text."""
        ...


class OpenAICompatBackend:
    """Any ``/v1/chat/completions`` server with JSON-schema output (llama.cpp, vLLM, Gemini, ...).

    ``max_retries`` waits and resends on HTTP 429 / 503. It is 0 on the robot, where falling back to
    TF-IDF beats a long silence, and raised only when recording responses.
    """

    max_retries = 0

    def __init__(self, params: LLMParams) -> None:
        self.p = params

    def complete(self, system: str, messages: list[Message], schema: dict) -> LLMResponse:
        """POST one request; network and HTTP errors become :class:`LLMError`."""
        import requests  # noqa: PLC0415

        body: dict[str, Any] = {
            "model": self.p.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": self.p.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "output", "strict": True, "schema": schema},
            },
        }
        if self.p.temperature is not None:
            body["temperature"] = self.p.temperature
        if self.p.seed is not None:
            body["seed"] = self.p.seed
        if self.p.effort:
            body["reasoning_effort"] = self.p.effort
        headers = {}
        if self.p.api_key_env:
            key = os.environ.get(self.p.api_key_env)
            if not key:
                raise LLMError(f"environment variable {self.p.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        url = f"{self.p.base_url}/chat/completions"
        try:
            for k in range(1 + self.max_retries):
                t0 = time.perf_counter()  # latency of the answered call, without the waiting
                r = requests.post(url, json=body, headers=headers, timeout=self.p.timeout_s)
                if r.status_code not in (429, 503) or k == self.max_retries:
                    break
                time.sleep(min(60, 10 * 2**k))
            r.raise_for_status()
            d = r.json()
            choice = d["choices"][0]
            text = choice["message"]["content"] or ""
        except (requests.RequestException, ValueError, KeyError, IndexError) as e:
            raise LLMError(f"{type(e).__name__}: {e}") from e
        use = d.get("usage") or {}
        return LLMResponse(
            text,
            (time.perf_counter() - t0) * 1e3,
            use.get("prompt_tokens", 0),
            use.get("completion_tokens", 0),
            choice.get("finish_reason") or "",
        )


class AnthropicBackend:
    """Claude API through the official SDK, with structured outputs.

    No sampling parameters (rejected by the API) and no server-side model fallback: in an
    experiment every response must come from the model named in the config, so a refusal counts as
    an LLM failure and the caller falls back to TF-IDF.
    """

    def __init__(self, params: LLMParams) -> None:
        try:
            import anthropic  # noqa: PLC0415
        except ImportError as e:
            raise LLMError("pip install -e .[anthropic]") from e
        self.p = params
        self._sdk = anthropic
        self._client = anthropic.Anthropic(timeout=params.timeout_s)

    def complete(self, system: str, messages: list[Message], schema: dict) -> LLMResponse:
        """One Messages API call; SDK errors become :class:`LLMError`."""
        out: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.p.effort:
            out["effort"] = self.p.effort
        t0 = time.perf_counter()
        try:
            r = self._client.messages.create(
                model=self.p.model,
                max_tokens=self.p.max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
                output_config=out,
            )
        except (self._sdk.APIStatusError, self._sdk.APIConnectionError) as e:
            raise LLMError(f"{type(e).__name__}: {e}") from e
        except self._sdk.AnthropicError as e:  # e.g. no credentials found
            raise LLMError(str(e)) from e
        if r.stop_reason == "refusal":
            raise LLMError("the model declined the request")
        u = r.usage
        return LLMResponse(
            "".join(b.text for b in r.content if b.type == "text"),
            (time.perf_counter() - t0) * 1e3,
            u.input_tokens
            + (u.cache_read_input_tokens or 0)
            + (u.cache_creation_input_tokens or 0),
            u.output_tokens,
            r.stop_reason or "",
        )


def make_backend(params: LLMParams) -> Backend:
    """Backend for ``params.provider``."""
    if params.provider == "openai_compat":
        return OpenAICompatBackend(params)
    if params.provider == "anthropic":
        return AnthropicBackend(params)
    raise ValueError(f"unknown LLM provider {params.provider!r}")


class LLMClient:
    """Cached LLM calls."""

    def __init__(
        self,
        params: LLMParams,
        backend: Backend | None = None,
        cache_path: str | Path | None = None,
        cache_only: bool = False,
    ) -> None:
        self.params = params
        self.cache_only = cache_only
        self._backend = backend
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", params.model) or "model"
        self.cache_path = resolve(cache_path or f"{CACHE_DIR}/{slug}.jsonl")
        self._cache: dict[str, LLMResponse] = {}
        self.n_live = 0
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                d = json.loads(line)
                self._cache[d["key"]] = LLMResponse(**d["response"])

    def key(self, system: str, messages: list[Message], schema: dict) -> str:
        """Hash of everything that determines the response (not timeouts or the server URL)."""
        p = asdict(self.params)
        ident = {
            k: p[k] for k in ("provider", "model", "temperature", "seed", "effort", "max_tokens")
        }
        blob = json.dumps([ident, system, messages, schema], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, system: str, messages: list[Message], schema: dict) -> LLMResponse:
        """Cached response, or a live call that is then recorded. Errors are never cached."""
        k = self.key(system, messages, schema)
        if k in self._cache:
            return self._cache[k]
        if self.cache_only:
            raise CacheMiss(
                f"no recorded response for {messages[-1]['content'][:60]!r}; run "
                "`python -m experiments.fill_llm_cache` with the LLM server running"
            )
        if self._backend is None:
            self._backend = make_backend(self.params)
        r = self._backend.complete(system, messages, schema)
        self.n_live += 1
        self._cache[k] = r
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"key": k, "last_message": messages[-1]["content"], "response": asdict(r)}
        with self.cache_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return r


@dataclass
class CallLog:
    """What one validated request cost: attempts, validation errors, latency."""

    attempts: int = 0
    errors: tuple[str, ...] = ()
    latency_ms: float = 0.0
    output: Any = None


def ask_validated(
    client: LLMClient,
    system: str,
    messages: list[Message],
    schema: dict,
    validate: Any,
) -> CallLog:
    """Call the LLM until ``validate(text)`` accepts, at most ``1 + max_regen`` times.

    ``validate`` returns ``(output, errors)``. Each regeneration shows the model its previous
    output and the errors: with greedy decoding (or a cache) repeating the same request would
    return the same invalid output. ``output`` stays ``None`` if every attempt fails.
    """
    log = CallLog()
    msgs = list(messages)
    all_errors: list[str] = []
    for _ in range(1 + client.params.max_regen):
        try:
            r = client.complete(system, msgs, schema)
        except LLMError as e:
            log.attempts += 1
            all_errors.append(f"llm_error: {e}")
            break  # the SDK / server already retried; do not keep the user waiting
        log.attempts += 1
        log.latency_ms += r.latency_ms
        out, errs = validate(r.text)
        if not errs:
            log.output = out
            break
        all_errors.extend(errs)
        msgs = [
            *msgs,
            {"role": "assistant", "content": r.text or "(empty)"},
            {
                "role": "user",
                "content": "That output is invalid: "
                + "; ".join(errs[:8])
                + ". Return the complete corrected JSON.",
            },
        ]
    log.errors = tuple(all_errors)
    return log
