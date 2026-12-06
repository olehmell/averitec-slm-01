"""SGLang OpenAI-compatible chat adapter with XGrammar JSON constraints and Qwen reasoning.

Each call leaves request and response receipts, so usage can be audited against the server.
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .controller import Generation, ModelError

SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


class SGLangModel:
    def __init__(self, base_url: str, model: dict, receipts: Path, seed: int,
                 deadline: float | None = None, clock=time.monotonic):
        self.base_url, self.model, self.receipts, self.seed = base_url.rstrip("/"), model, Path(receipts), seed
        self.deadline, self.clock = deadline, clock
        self.receipts.mkdir(parents=True, exist_ok=True)

    def _write(self, key: str, kind: str, value) -> None:
        (self.receipts / f"{key}.{kind}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1))

    def generate(self, *, role, messages, schema, max_tokens, extra: dict | None = None):
        payload = {
            "model": self.model["id"], "messages": messages, "max_tokens": max_tokens, "stream": False,
            "seed": self.seed, "chat_template_kwargs": {"enable_thinking": self.model["enable_thinking"]},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": f"aeo_{role}", "strict": True, "schema": schema}},
            **{name: self.model[name] for name in SAMPLING},
            # Request-level SGLang fields such as custom_params or continue_final_message.
            **(extra or {}),
        }
        adapter = (self.model.get("role_adapters") or {}).get(role)
        if adapter:  # the LoRA adapter served for this role; other roles use the base model
            payload["lora_path"] = adapter
        timeout = self.model["request_timeout_seconds"]
        if self.deadline is not None:
            timeout = max(1.0, min(timeout, self.deadline - self.clock()))
        key, started = f"{role}-{uuid.uuid4().hex[:12]}", self.clock()
        self._write(key, "request", {"role": role, "timeout_seconds": timeout, "payload": payload})
        request = Request(self.base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=timeout) as response:
                raw = json.load(response)
        except HTTPError as exc:
            body = exc.read().decode(errors="replace")[:4000]
            self._write(key, "error", {"type": "HTTPError", "status": exc.code, "body": body,
                                       "seconds": self.clock() - started})
            raise ModelError(f"{role}: HTTP {exc.code}: {body[:300]}") from None
        except (URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            self._write(key, "error", {"type": type(exc).__name__, "message": str(exc)[:1000],
                                       "seconds": self.clock() - started})
            raise ModelError(f"{role}: {type(exc).__name__} after {self.clock() - started:.0f}s") from None
        seconds = self.clock() - started
        self._write(key, "response", {"seconds": seconds, "raw": raw})
        usage, choice = raw["usage"], raw["choices"][0]
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens")) or 0
        return Generation(text=choice["message"].get("content") or "", input_tokens=usage["prompt_tokens"],
                          output_tokens=usage["completion_tokens"], reasoning_tokens=reasoning,
                          seconds=round(seconds, 3), finish_reason=choice.get("finish_reason") or "unknown")
