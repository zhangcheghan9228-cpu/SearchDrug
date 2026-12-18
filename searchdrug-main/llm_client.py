"""Unified frozen-LLM inference backends (local HuggingFace bf16 and OpenAI-compatible vLLM)."""

from __future__ import annotations

import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import SearchConfig

LLM_HUB_IDS: dict[str, str] = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
}


def resolve_llm_path(llm_name: str) -> str:
    """Resolve short backbone alias to official HuggingFace Hub repo ID (or pass through local path)."""
    return LLM_HUB_IDS.get(llm_name, llm_name)


def _select_torch_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class LocalLLMClient:
    """Local HuggingFace native bfloat16 frozen-weight inference client."""

    def __init__(self, config: SearchConfig, model_path_override: str | None = None) -> None:
        self.config = config
        self.model_path = (
            model_path_override.strip()
            if model_path_override and model_path_override.strip()
            else resolve_llm_path(config.llm_name)
        )
        self.dtype = _select_torch_dtype()
        self.use_cuda = torch.cuda.is_available() and config.n_gpus > 0

        if (":" in self.model_path or self.model_path.startswith(("/", "."))) and not Path(self.model_path).exists():
            raise FileNotFoundError(f"Local model directory not found: {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"torch_dtype": self.dtype, "low_cpu_mem_usage": True}
        if self.use_cuda and config.n_gpus == 1:
            load_kwargs["device_map"] = {"": 0}
        elif self.use_cuda and config.n_gpus > 1:
            load_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        if not self.use_cuda:
            self.model = self.model.to("cpu")
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

    @property
    def input_device(self) -> torch.device:
        return self.model.device

    def format_chat_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if getattr(self.tokenizer, "chat_template", None) is not None:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        system_prompt: str | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
    ) -> str:
        formatted = self.format_chat_prompt(prompt=prompt, system_prompt=system_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.input_device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        use_sample = self.config.do_sample if do_sample is None else do_sample
        use_temp = self.config.temperature if temperature is None else temperature

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": use_sample,
            "use_cache": True,
        }
        if use_sample:
            gen_kwargs["temperature"] = use_temp
            gen_kwargs["top_p"] = 0.9
            gen_kwargs["top_k"] = 50
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        if repetition_penalty is not None and repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        return self.tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()


class OpenAICompatibleLLMClient:
    """OpenAI-compatible HTTP client for local vLLM serving (e.g., 2x GPU bf16 Llama-3.1-70B)."""

    def __init__(
        self,
        config: SearchConfig,
        api_base: str,
        api_model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 90.0,
        max_retries: int = 8,
    ) -> None:
        self.config = config
        self.api_base = api_base.rstrip("/")
        self.api_model = api_model.strip()
        self.chat_url = f"{self.api_base}/chat/completions"
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self._api_key = (api_key or os.environ.get(api_key_env, "") or "EMPTY").strip()
        self._supports_rep_penalty = True
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        system_prompt: str | None = None,
        do_sample: bool | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        use_sample = self.config.do_sample if do_sample is None else do_sample
        use_temp = self.config.temperature if temperature is None else temperature

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self._lock:
                allow_rep = self._supports_rep_penalty
            payload: dict[str, Any] = {
                "model": self.api_model,
                "messages": messages,
                "max_tokens": int(max_new_tokens),
            }
            if use_sample:
                payload["temperature"] = float(use_temp)
                payload["top_p"] = 0.9
            else:
                payload["temperature"] = 0.0
                payload["seed"] = int(self.config.seed)
            if repetition_penalty is not None and repetition_penalty != 1.0:
                if allow_rep:
                    payload["repetition_penalty"] = float(repetition_penalty)
                else:
                    payload["frequency_penalty"] = 0.2

            req = urllib.request.Request(
                self.chat_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                return str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            except urllib.error.HTTPError as err:
                err_body = err.read().decode("utf-8", errors="replace")
                if err.code == 400 and allow_rep and "repetition_penalty" in err_body.lower():
                    with self._lock:
                        self._supports_rep_penalty = False
                    continue
                if err.code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(min(45.0, (2.0 ** attempt) + random.uniform(0.2, 1.2)))
                    last_err = err
                    continue
                raise RuntimeError(f"HTTP {err.code}: {err_body[:400]}") from err
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as err:
                if attempt < self.max_retries:
                    time.sleep(min(45.0, (2.0 ** attempt) + random.uniform(0.2, 1.2)))
                    last_err = err
                    continue
                raise RuntimeError(f"API retries exhausted: {err}") from err
        raise RuntimeError(f"API failed: {last_err}")
