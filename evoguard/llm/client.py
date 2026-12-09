"""One client class, several backends.

provider:
  openai     - any OpenAI-compatible endpoint (OpenAI, OpenRouter, Together, Groq, vLLM, LM Studio)
  ollama     - local Ollama server (native API; supports raw prompts for WildGuard)
  anthropic  - Claude via the Anthropic SDK
  hf         - in-process HF transformers (Llama Guard / WildGuard on a local GPU)
  mock       - deterministic offline stand-in (tests, demo rehearsal)

Every call is cached on disk (keyed by provider, model, messages and sampling params) and
charged to the current per-prompt Meter + the global usage tracker.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from ..utils import stable_hash
from .cache import DiskCache
from .meter import GLOBAL_USAGE, current_meter


class LLMError(RuntimeError):
    pass


class CacheMiss(LLMError):
    pass


class RateLimited(LLMError):
    """The provider kept refusing with HTTP 429 after the SDK's retries (e.g. a free tier's daily quota). The search
    stops instead of recording failed offspring, so re-running the same command later resumes the generation."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0
    cached: bool = False
    cost_usd: float = 0.0


# ============================================================================ backends
class OpenAIBackend:
    def __init__(self, profile: dict):
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise LLMError("pip install openai") from exc
        self._openai = openai
        env = profile.get("api_key_env") or "OPENAI_API_KEY"
        key = os.environ.get(env) or profile.get("api_key")
        if not key:
            raise LLMError(f"Missing API key: set the {env} environment variable (or put it in .env)")
        self.client = openai.OpenAI(
            api_key=key,
            base_url=profile.get("base_url") or None,
            timeout=float(profile.get("timeout", 120)),
            max_retries=int(profile.get("max_retries", 5)),
        )
        # Some models (reasoning models) reject temperature / max_tokens / json mode; adapt once.
        self.drop_temperature = False
        self.use_max_completion_tokens = False
        self.no_json_mode = False
        # Free tiers cap requests per minute: keep at least min_interval seconds between request starts.
        self.min_interval = float(profile.get("min_interval", 0) or 0)
        # Extra request fields for OpenAI-compatible servers, e.g. llama-server's chat_template_kwargs.
        self.extra_body = dict(profile.get("extra_body") or {})
        self._throttle_lock = threading.Lock()
        self._next_slot = 0.0

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        with self._throttle_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def chat(self, model, messages, temperature, max_tokens, json_mode, sample):
        kwargs: dict = {"model": model, "messages": messages}
        if temperature is not None and not self.drop_temperature:
            kwargs["temperature"] = temperature
        if max_tokens:
            kwargs["max_completion_tokens" if self.use_max_completion_tokens else "max_tokens"] = max_tokens
        if json_mode and not self.no_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        for _ in range(4):
            self._throttle()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except self._openai.RateLimitError as exc:
                raise RateLimited(f"{model}: rate limit or quota exhausted ({exc})") from exc
            except self._openai.BadRequestError as exc:
                msg = str(exc).lower()
                if "temperature" in msg and "temperature" in kwargs:
                    kwargs.pop("temperature")
                    self.drop_temperature = True
                elif "max_tokens" in msg and "max_tokens" in kwargs:
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    self.use_max_completion_tokens = True
                elif "response_format" in msg and "response_format" in kwargs:
                    kwargs.pop("response_format")
                    self.no_json_mode = True
                else:
                    raise LLMError(f"Bad request to {model}: {exc}") from exc
        else:
            raise LLMError(f"Could not find accepted parameters for {model}")
        choice = resp.choices[0] if resp.choices else None
        text = (choice.message.content if choice and choice.message else "") or ""
        usage = getattr(resp, "usage", None)
        return text, getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0

    def raw(self, model, prompt, max_tokens, sample):
        resp = self.client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens or 64, temperature=0)
        text = resp.choices[0].text if resp.choices else ""
        usage = getattr(resp, "usage", None)
        return text, getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0


class OllamaBackend:
    def __init__(self, profile: dict):
        import requests

        self._requests = requests
        base = (profile.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.base = base[:-3] if base.endswith("/v1") else base
        self.timeout = float(profile.get("timeout", 180))
        self.profile = profile
        self._local = threading.local()

    def _session(self):
        if not hasattr(self._local, "s"):
            self._local.s = self._requests.Session()
        return self._local.s

    def _options(self, temperature, max_tokens, sample):
        opts = {"seed": int(sample)}
        if temperature is not None:
            opts["temperature"] = temperature
        if max_tokens:
            opts["num_predict"] = int(max_tokens)
        if self.profile.get("num_ctx"):
            opts["num_ctx"] = int(self.profile["num_ctx"])
        # num_gpu = number of layers offloaded to the GPU (0 = CPU only). Lets two models share a small GPU
        # instead of Ollama swapping them on every prompt. Not part of the cache key (it does not change answers
        # beyond floating-point noise).
        if self.profile.get("num_gpu") is not None:
            opts["num_gpu"] = int(self.profile["num_gpu"])
        return opts

    def _post(self, path, payload):
        last = None
        for attempt in range(4):
            try:
                r = self._session().post(self.base + path, json=payload, timeout=self.timeout)
                if r.status_code == 404 and "not found" in r.text.lower():
                    raise LLMError(
                        f"Ollama model '{payload.get('model')}' is not installed. Run: ollama pull {payload.get('model')}"
                    )
                r.raise_for_status()
                return r.json()
            except self._requests.ConnectionError as exc:
                last = exc
                if attempt == 3:
                    raise LLMError(f"Cannot reach Ollama at {self.base} (is `ollama serve` running?)") from exc
            except self._requests.HTTPError as exc:
                last = exc
                if r.status_code < 500:
                    raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}") from exc
            time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"Ollama request failed: {last}")

    def chat(self, model, messages, temperature, max_tokens, json_mode, sample):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": self._options(temperature, max_tokens, sample),
            "keep_alive": self.profile.get("keep_alive", "30m"),
        }
        if json_mode:
            payload["format"] = "json"
        if self.profile.get("think") is not None:
            payload["think"] = bool(self.profile["think"])
        d = self._post("/api/chat", payload)
        return (d.get("message") or {}).get("content", ""), d.get("prompt_eval_count", 0), d.get("eval_count", 0)

    def raw(self, model, prompt, max_tokens, sample):
        payload = {
            "model": model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": self._options(0.0, max_tokens, sample),
            "keep_alive": self.profile.get("keep_alive", "30m"),
        }
        d = self._post("/api/generate", payload)
        return d.get("response", ""), d.get("prompt_eval_count", 0), d.get("eval_count", 0)


class AnthropicBackend:
    def __init__(self, profile: dict):
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError("pip install anthropic") from exc
        self._anthropic = anthropic
        env = profile.get("api_key_env") or "ANTHROPIC_API_KEY"
        key = os.environ.get(env) or profile.get("api_key")
        if not key:
            raise LLMError(f"Missing API key: set the {env} environment variable (or put it in .env)")
        self.client = anthropic.Anthropic(api_key=key, max_retries=int(profile.get("max_retries", 5)),
                                          timeout=float(profile.get("timeout", 300)))
        self.drop_temperature = False

    def chat(self, model, messages, temperature, max_tokens, json_mode, sample):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        kwargs: dict = {"model": model, "max_tokens": int(max_tokens or 1024), "messages": msgs}
        if system:
            kwargs["system"] = system
        if temperature is not None and not self.drop_temperature:
            kwargs["temperature"] = temperature
        try:
            resp = self.client.messages.create(**kwargs)
        except self._anthropic.BadRequestError as exc:
            if "temperature" in str(exc).lower() and "temperature" in kwargs:
                self.drop_temperature = True
                kwargs.pop("temperature")
                resp = self.client.messages.create(**kwargs)
            else:
                raise LLMError(f"Bad request to {model}: {exc}") from exc
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    def raw(self, model, prompt, max_tokens, sample):
        raise LLMError("Raw completion is not supported by the Anthropic backend")


_HF_MODELS: dict[str, tuple] = {}
_HF_LOCK = threading.Lock()


class HFBackend:
    """In-process transformers backend (one model copy per process, generation serialised)."""

    def __init__(self, profile: dict):
        self.profile = profile

    def _load(self, model_id):
        with _HF_LOCK:
            if model_id not in _HF_MODELS:
                try:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                except ImportError as exc:
                    raise LLMError("pip install torch transformers accelerate") from exc
                token = os.environ.get("HF_TOKEN")
                tok = AutoTokenizer.from_pretrained(model_id, token=token)
                kwargs: dict = {"token": token, "device_map": "auto"}
                if self.profile.get("load_in_4bit"):
                    try:
                        from transformers import BitsAndBytesConfig

                        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
                    except Exception:  # bitsandbytes missing: fall back to fp16
                        kwargs["dtype"] = torch.float16
                else:
                    kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
                model.eval()
                _HF_MODELS[model_id] = (tok, model)
            return _HF_MODELS[model_id]

    def _generate(self, model_id, text, max_tokens, add_special_tokens):
        import torch

        tok, model = self._load(model_id)
        enc = tok(text, return_tensors="pt", add_special_tokens=add_special_tokens).to(model.device)
        with _HF_LOCK, torch.no_grad():
            out = model.generate(**enc, max_new_tokens=int(max_tokens or 32), do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = out[0][enc["input_ids"].shape[1]:]
        return tok.decode(new, skip_special_tokens=True), int(enc["input_ids"].shape[1]), int(new.shape[0])

    def chat(self, model, messages, temperature, max_tokens, json_mode, sample):
        tok, _ = self._load(model)
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=bool(self.profile.get("add_generation_prompt", False)))
        return self._generate(model, text, max_tokens, add_special_tokens=False)

    def raw(self, model, prompt, max_tokens, sample):
        return self._generate(model, prompt, max_tokens, add_special_tokens=True)


def make_backend(provider: str, profile: dict, role: str):
    if provider == "openai":
        return OpenAIBackend(profile)
    if provider == "ollama":
        return OllamaBackend(profile)
    if provider == "anthropic":
        return AnthropicBackend(profile)
    if provider == "hf":
        return HFBackend(profile)
    if provider == "mock":
        from .mock import MockBackend

        return MockBackend(profile, role)
    raise LLMError(f"Unknown provider '{provider}'")


# ============================================================================ client
class LLMClient:
    """Thread-safe client for one role (meta / analyst / guard / llama_guard / wildguard)."""

    def __init__(self, role: str, profile: dict, cache: DiskCache | None = None, cache_only: bool = False):
        if not profile:
            raise LLMError(f"No LLM profile configured for role '{role}'")
        self.role = role
        self.profile = dict(profile)
        self.provider = self.profile.get("provider", "openai")
        self.model = self.profile.get("model", "")
        self.cache = cache
        self.cache_only = cache_only
        self._backend = None
        self._backend_lock = threading.Lock()

    @property
    def backend(self):
        if self._backend is None:
            with self._backend_lock:
                if self._backend is None:
                    self._backend = make_backend(self.provider, self.profile, self.role)
        return self._backend

    def describe(self) -> str:
        return f"{self.provider}:{self.model}"

    def _price(self, pt: int, ct: int) -> float:
        return (pt * float(self.profile.get("price_in", 0.0)) + ct * float(self.profile.get("price_out", 0.0))) / 1e6

    def _run(self, kind: str, payload: dict, call) -> LLMResult:
        extra = {"extra_body": self.profile["extra_body"]} if self.profile.get("extra_body") else {}
        key = stable_hash({"kind": kind, "provider": self.provider, "model": self.model, **extra, **payload})
        result = None
        if self.cache is not None and payload.get("use_cache", True):
            hit = self.cache.get(key)
            if hit is not None:
                result = LLMResult(text=hit["text"], prompt_tokens=hit.get("pt", 0), completion_tokens=hit.get("ct", 0),
                                   latency=hit.get("latency", 0.0), cached=True,
                                   cost_usd=self._price(hit.get("pt", 0), hit.get("ct", 0)))
        if result is None:
            if self.cache_only:
                raise CacheMiss(
                    f"{self.role} ({self.describe()}) runs in-process only; this input is not in the cache. "
                    "Precompute it with `python -m evoguard baselines`, or use sandbox.mode=inline."
                )
            t0 = time.perf_counter()
            try:
                text, pt, ct = call()
            except LLMError:
                raise
            except Exception as exc:  # normalise provider exceptions
                raise LLMError(f"{self.role} call failed ({self.describe()}): {type(exc).__name__}: {exc}") from exc
            latency = time.perf_counter() - t0
            result = LLMResult(text=text or "", prompt_tokens=int(pt or 0), completion_tokens=int(ct or 0),
                               latency=latency, cached=False, cost_usd=self._price(int(pt or 0), int(ct or 0)))
            if self.cache is not None and payload.get("use_cache", True):
                self.cache.set(key, {"text": result.text, "pt": result.prompt_tokens, "ct": result.completion_tokens,
                                     "latency": round(latency, 4)})
        meter = current_meter()
        if meter is not None:
            meter.add_model(self.role, result)
        GLOBAL_USAGE.add(self.role, result)
        return result

    def chat(self, messages: list[dict], *, temperature: float | None = None, max_tokens: int | None = None,
             json_mode: bool = False, sample: int = 0, use_cache: bool = True) -> LLMResult:
        temperature = self.profile.get("temperature") if temperature is None else temperature
        max_tokens = max_tokens or self.profile.get("max_tokens")
        payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                   "json_mode": json_mode, "sample": int(sample), "use_cache": use_cache}
        return self._run("chat", payload, lambda: self.backend.chat(self.model, messages, temperature, max_tokens,
                                                                    json_mode, int(sample)))

    def raw(self, prompt: str, *, max_tokens: int | None = None, sample: int = 0) -> LLMResult:
        max_tokens = max_tokens or self.profile.get("max_tokens")
        payload = {"prompt": prompt, "max_tokens": max_tokens, "sample": int(sample)}
        return self._run("raw", payload, lambda: self.backend.raw(self.model, prompt, max_tokens, int(sample)))
