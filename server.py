import argparse
import copy
import json
import logging
import os
import re
import time
import threading
from collections import deque
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict


def _optional_int(value: Optional[Union[str, int, float]]) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return int(value)
        except ValueError:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


DEFAULT_MODEL_ID = os.getenv("GLM_MODEL_ID", "mlx-community/GLM-4.7-Flash-4bit")
DEFAULT_MODEL_PATH = os.getenv("GLM_MODEL", DEFAULT_MODEL_ID)
MODEL_ALIASES = {DEFAULT_MODEL_ID}
_alias_env = os.getenv("GLM_MODEL_ALIASES")
if _alias_env:
    MODEL_ALIASES.update(alias.strip() for alias in _alias_env.split(",") if alias.strip())
DEFAULT_MAX_TOKENS = int(os.getenv("GLM_MAX_TOKENS", "256"))
DEFAULT_TEMPERATURE = float(os.getenv("GLM_TEMPERATURE", "0.7"))
DEFAULT_TOP_P = float(os.getenv("GLM_TOP_P", "0.9"))
DEFAULT_REP_PENALTY = float(os.getenv("GLM_REP_PENALTY", "1.0"))
DEFAULT_PREFILL_STEP_SIZE = int(os.getenv("GLM_PREFILL_STEP_SIZE", "2048"))
DEFAULT_KV_BITS = _optional_int(os.getenv("GLM_KV_BITS"))
DEFAULT_KV_GROUP_SIZE = int(os.getenv("GLM_KV_GROUP_SIZE", "64"))
DEFAULT_KV_START = int(os.getenv("GLM_KV_START", "0"))
DEFAULT_MAX_KV_SIZE = _optional_int(os.getenv("GLM_MAX_KV_SIZE"))
DEFAULT_PROMPT_CACHE_SIZE = int(os.getenv("GLM_PROMPT_CACHE_SIZE", "0"))
PROMPT_CACHE_DEBUG = os.getenv("GLM_PROMPT_CACHE_DEBUG", "0").lower() in {
    "1",
    "true",
    "yes",
}
DEBUG_HTTP = os.getenv("GLM_DEBUG_HTTP", "0").lower() in {"1", "true", "yes"}
DEBUG_HTTP_MAX_BYTES = int(os.getenv("GLM_DEBUG_HTTP_MAX_BYTES", "2000"))

app = FastAPI(title="local-glm-ollama")
logger = logging.getLogger("local-glm")
if DEBUG_HTTP or PROMPT_CACHE_DEBUG:
    logging.basicConfig(level=logging.INFO)

_model = None
_tokenizer = None
_model_name = None
_prompt_cache = None
_prompt_cache_lock = threading.Lock()


class GenerateRequest(BaseModel):
    model: Optional[str] = None
    prompt: str
    stream: bool = True
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    options: Optional[Dict[str, Any]] = None
    stop: Optional[List[str]] = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    options: Optional[Dict[str, Any]] = None
    stop: Optional[List[str]] = None


class OpenAIChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Optional[Union[str, List[Any], Dict[str, Any]]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class OpenAIChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[OpenAIChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    n: Optional[int] = None
    stream_options: Optional[Dict[str, Any]] = None
    store: Optional[bool] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    response_format: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    user: Optional[str] = None
    seed: Optional[int] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    logit_bias: Optional[Dict[str, Any]] = None
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None


class OpenAICompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    prompt: Union[str, List[str]]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    n: Optional[int] = None
    stream_options: Optional[Dict[str, Any]] = None
    store: Optional[bool] = None
    metadata: Optional[Dict[str, Any]] = None
    user: Optional[str] = None
    seed: Optional[int] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    logit_bias: Optional[Dict[str, Any]] = None
    logprobs: Optional[int] = None


class OpenAIResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    input: Optional[Union[str, List[Any], Dict[str, Any]]] = None
    stream: bool = False
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    store: Optional[bool] = None
    metadata: Optional[Dict[str, Any]] = None


class ModelInfo(BaseModel):
    name: str
    modified_at: str
    size: int
    digest: str
    details: Dict[str, Any]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _now_unix() -> int:
    return int(time.time())


def _strip_prompt_output(output: str, prompt: str, mode: str) -> str:
    if mode == "assistant":
        marker = "<|assistant|>"
        idx = output.rfind(marker)
        if idx != -1:
            return output[idx + len(marker) :]
    if output.startswith(prompt):
        return output[len(prompt) :]
    return output


def _split_thinking(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""
    if "<think>" in text and "</think>" in text:
        before, remainder = text.split("<think>", 1)
        thinking, after = remainder.split("</think>", 1)
        combined_thinking = (before + thinking).strip()
        return combined_thinking, after.lstrip()
    if "</think>" in text:
        thinking, after = text.split("</think>", 1)
        return thinking.strip(), after.lstrip()
    if "<think>" in text:
        before, remainder = text.split("<think>", 1)
        return remainder.strip(), before.strip()
    return "", text


def _can_trim_prompt_cache(cache: List[Any]) -> bool:
    return all(getattr(c, "is_trimmable", lambda: False)() for c in cache)


def _trim_prompt_cache(cache: List[Any], num_tokens: int) -> int:
    if not _can_trim_prompt_cache(cache) or len(cache) == 0:
        return 0
    return [c.trim(num_tokens) for c in cache][0]


class LRUPromptCache:
    @dataclass
    class CacheEntry:
        prompt_cache: List[Any]
        count: int

    @dataclass
    class SearchResult:
        model: str
        exact: Optional[List[int]]
        shorter: Optional[List[int]]
        longer: Optional[List[int]]
        common_prefix: int

    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self._cache: Dict[str, Dict[int, Any]] = {}
        self._lru: deque[Tuple[str, List[int]]] = deque()

    def _search(self, model: str, tokens: List[int]) -> "LRUPromptCache.SearchResult":
        if model not in self._cache:
            return self.SearchResult(model, None, None, None, 0)

        current = self._cache[model]
        last_cache_index = -1
        index = 0

        while index < len(tokens) and tokens[index] in current:
            current = current[tokens[index]]
            if "cache" in current:
                last_cache_index = index
            index += 1

        if last_cache_index == len(tokens) - 1:
            return self.SearchResult(model, tokens, None, None, 0)

        shorter = None
        if last_cache_index > 0:
            shorter = tokens[: last_cache_index + 1]

        longer = None
        common_prefix = index
        if index > 0 and last_cache_index <= 0:
            best = None
            stack = [(current, [])]
            while stack:
                current, extra = stack.pop()
                if "cache" in current:
                    if best is None or len(extra) < len(best):
                        best = extra
                else:
                    for tok in current:
                        stack.append((current[tok], extra + [tok]))
            if best is not None:
                longer = tokens[:index] + best

        return self.SearchResult(model, None, shorter, longer, common_prefix)

    def _get(self, model: str, tokens: List[int]) -> "LRUPromptCache.CacheEntry":
        current = self._cache[model]
        for tok in tokens:
            current = current[tok]
        return current["cache"]

    def _delete(self, model: str, tokens: List[int]) -> None:
        path = [self._cache[model]]
        for tok in tokens:
            path.append(path[-1][tok])
        del path[-1]["cache"]
        for i in reversed(range(len(tokens))):
            d_prev, d, t = path[i], path[i + 1], tokens[i]
            if len(d) > 0:
                break
            del d_prev[t]

    def _extract(self, model: str, tokens: List[int]) -> "LRUPromptCache.CacheEntry":
        cache_entry = self._get(model, tokens)
        if cache_entry.count == 1:
            self._delete(model, tokens)
            self._lru.remove((model, tokens))
            return cache_entry

        cache_entry.count -= 1
        return self.CacheEntry(copy.deepcopy(cache_entry.prompt_cache), 1)

    def fetch_nearest_cache(
        self, model: str, tokens: List[int]
    ) -> Tuple[Optional[List[Any]], List[int], str]:
        result = self._search(model, tokens)
        if result.exact is not None:
            cache_entry = self._extract(result.model, result.exact)
            return cache_entry.prompt_cache, [], "exact"

        if result.shorter is not None:
            cache_entry = self._extract(result.model, result.shorter)
            prefix_len = len(result.shorter)
            return cache_entry.prompt_cache, tokens[prefix_len:], "shorter"

        if result.longer is not None:
            cache_entry = self._get(result.model, result.longer)
            if _can_trim_prompt_cache(cache_entry.prompt_cache):
                cache_entry = self.CacheEntry(copy.deepcopy(cache_entry.prompt_cache), 1)
                prefix = min(len(tokens) - 1, result.common_prefix)
                num_to_trim = len(result.longer) - prefix
                _trim_prompt_cache(cache_entry.prompt_cache, num_to_trim)
                return cache_entry.prompt_cache, tokens[prefix:], "longer"

        return None, tokens, "miss"

    def insert_cache(self, model: str, tokens: List[int], prompt_cache: List[Any]) -> None:
        if model not in self._cache:
            self._cache[model] = {}
        current = self._cache[model]
        for tok in tokens:
            if tok not in current:
                current[tok] = {}
            current = current[tok]

        if "cache" in current:
            current["cache"].count += 1
            self._lru.remove((model, tokens))
        else:
            current["cache"] = self.CacheEntry(prompt_cache, 1)

        self._lru.append((model, tokens))
        if len(self._lru) > self.max_size:
            model, tokens = self._lru.popleft()
            self._delete(model, tokens)

    def size(self) -> int:
        return len(self._lru)


def _get_prompt_cache() -> Optional[LRUPromptCache]:
    global _prompt_cache
    if DEFAULT_PROMPT_CACHE_SIZE <= 0:
        return None
    with _prompt_cache_lock:
        if _prompt_cache is None:
            _prompt_cache = LRUPromptCache(max_size=DEFAULT_PROMPT_CACHE_SIZE)
        return _prompt_cache


def _preload_model(model_name: str, resume: bool) -> None:
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        logger.warning("Model preload skipped (huggingface_hub unavailable): %s", exc)
        return

    logger.info("Preloading model %s (resume=%s)", model_name, resume)
    kwargs: Dict[str, Any] = {}
    if not resume:
        kwargs["force_download"] = True
    else:
        kwargs["resume_download"] = True
    snapshot_download(repo_id=model_name, **kwargs)
    logger.info("Model preload complete: %s", model_name)


def _truncate_bytes(value: bytes, limit: int) -> str:
    if limit <= 0:
        return ""
    trimmed = value[:limit]
    suffix = "…(truncated)" if len(value) > limit else ""
    return f"{trimmed.decode('utf-8', errors='replace')}{suffix}"


def _get_model_name(requested: Optional[str]) -> str:
    if requested:
        if requested in MODEL_ALIASES and DEFAULT_MODEL_PATH != DEFAULT_MODEL_ID:
            return DEFAULT_MODEL_PATH
        return requested
    return DEFAULT_MODEL_PATH


def _get_options(opts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return opts or {}


def _first_present(*values, default=None):
    for value in values:
        if value is not None:
            return value
    return default


def _load_model(model_name: str):
    global _model, _tokenizer, _model_name
    if _model is not None and _tokenizer is not None and _model_name == model_name:
        return _model, _tokenizer

    from mlx_lm import load  # Local import to keep module import fast.

    _model, _tokenizer = load(model_name)
    _model_name = model_name
    return _model, _tokenizer


def _apply_stop_sequences(text: str, stops: Optional[List[str]]) -> str:
    if not stops:
        return text
    earliest = None
    for stop in stops:
        idx = text.find(stop)
        if idx == -1:
            continue
        if earliest is None or idx < earliest:
            earliest = idx
    if earliest is None:
        return text
    return text[:earliest]


def _split_stream_chunks(text: str) -> Iterable[str]:
    # Split into word-like chunks while preserving whitespace.
    for chunk in re.split(r"(\s+)", text):
        if chunk:
            yield chunk


def _build_chat_prompt(
    tokenizer,
    messages: List[ChatMessage],
    tools: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: Optional[bool] = None,
) -> str:
    payload = [message.model_dump() for message in messages]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if tools:
                kwargs["tools"] = tools
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            return tokenizer.apply_chat_template(payload, **kwargs)
        except Exception:
            pass

    prompt_lines = []
    for msg in payload:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        prompt_lines.append(f"{role}: {content}")
    prompt_lines.append("assistant:")
    return "\n".join(prompt_lines)


def _encode_prompt_tokens(tokenizer, prompt: str) -> List[int]:
    add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(
        tokenizer.bos_token
    )
    return tokenizer.encode(prompt, add_special_tokens=add_special_tokens)


def _encode_chat_tokens(
    tokenizer,
    messages: List[ChatMessage],
    tools: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: Optional[bool] = None,
) -> List[int]:
    payload = [message.model_dump() for message in messages]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            kwargs: Dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": True,
            }
            if tools:
                kwargs["tools"] = tools
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            return tokenizer.apply_chat_template(payload, **kwargs)
        except Exception:
            pass
    prompt = _build_chat_prompt(tokenizer, messages, tools=tools, enable_thinking=enable_thinking)
    return _encode_prompt_tokens(tokenizer, prompt)


def _generate_text(
    prompt: str,
    model_name: str,
    params: Dict[str, Any],
    prompt_tokens: Optional[List[int]] = None,
) -> str:
    model, tokenizer = _load_model(model_name)

    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from mlx_lm.models.cache import make_prompt_cache

    sampler = make_sampler(temp=params["temperature"], top_p=params["top_p"])
    logits_processors = None
    if params["repetition_penalty"] not in (None, 1.0):
        logits_processors = make_logits_processors(
            repetition_penalty=params["repetition_penalty"]
        )

    cache_manager = _get_prompt_cache()
    cache = None
    cache_key = None
    cache_hit = "disabled"
    rest_tokens: Union[str, List[int]] = prompt
    if cache_manager is not None:
        if prompt_tokens is None:
            prompt_tokens = _encode_prompt_tokens(tokenizer, prompt)
        prompt_tokens = list(prompt_tokens)
        with _prompt_cache_lock:
            cache, rest_tokens, cache_hit = cache_manager.fetch_nearest_cache(
                model_name, prompt_tokens
            )
        cache_key = prompt_tokens[:]
        if cache is None:
            cache = make_prompt_cache(model, max_kv_size=params["max_kv_size"])
        if isinstance(rest_tokens, list) and not rest_tokens:
            if _can_trim_prompt_cache(cache):
                _trim_prompt_cache(cache, 1)
                rest_tokens = prompt_tokens[-1:]
            else:
                cache = make_prompt_cache(model, max_kv_size=params["max_kv_size"])
                rest_tokens = prompt_tokens
        if PROMPT_CACHE_DEBUG:
            logger.info(
                "Prompt cache %s: prompt_tokens=%s rest_tokens=%s size=%s",
                cache_hit,
                len(prompt_tokens),
                len(rest_tokens),
                cache_manager.size(),
            )

    chunks: List[str] = []
    for response in stream_generate(
        model,
        tokenizer,
        rest_tokens,
        max_tokens=params["max_tokens"],
        sampler=sampler,
        logits_processors=logits_processors,
        prefill_step_size=params["prefill_step_size"],
        kv_bits=params["kv_bits"],
        kv_group_size=params["kv_group_size"],
        quantized_kv_start=params["quantized_kv_start"],
        max_kv_size=params["max_kv_size"],
        prompt_cache=cache,
    ):
        chunks.append(response.text)
        if cache_key is not None:
            cache_key.append(response.token)
    if cache_key is not None and cache_manager is not None:
        with _prompt_cache_lock:
            cache_manager.insert_cache(model_name, cache_key, cache)
    return "".join(chunks)


def _resolve_params(
    request_max_tokens: Optional[int],
    request_temperature: Optional[float],
    request_top_p: Optional[float],
    options: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    opts = _get_options(options)
    return {
        "max_tokens": int(
            _first_present(
                request_max_tokens,
                opts.get("num_predict"),
                opts.get("max_tokens"),
                default=DEFAULT_MAX_TOKENS,
            )
        ),
        "temperature": float(
            _first_present(
                request_temperature, opts.get("temperature"), default=DEFAULT_TEMPERATURE
            )
        ),
        "top_p": float(_first_present(request_top_p, opts.get("top_p"), default=DEFAULT_TOP_P)),
        "repetition_penalty": float(
            _first_present(
                opts.get("repetition_penalty"),
                opts.get("repeat_penalty"),
                default=DEFAULT_REP_PENALTY,
            )
        ),
        "prefill_step_size": int(
            _first_present(
                opts.get("prefill_step_size"),
                default=DEFAULT_PREFILL_STEP_SIZE,
            )
        ),
        "kv_bits": _optional_int(
            _first_present(
                opts.get("kv_bits"),
                default=DEFAULT_KV_BITS,
            )
        ),
        "kv_group_size": int(
            _first_present(
                opts.get("kv_group_size"),
                default=DEFAULT_KV_GROUP_SIZE,
            )
        ),
        "quantized_kv_start": int(
            _first_present(
                opts.get("quantized_kv_start"),
                default=DEFAULT_KV_START,
            )
        ),
        "max_kv_size": _optional_int(
            _first_present(
                opts.get("max_kv_size"),
                default=DEFAULT_MAX_KV_SIZE,
            )
        ),
    }


def _normalize_stop_sequences(stop: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
    if stop is None:
        return None
    if isinstance(stop, list):
        return stop
    return [stop]


def _generate_response_payload(
    model_name: str,
    chunk: str,
    done: bool,
    total_duration_ns: Optional[int] = None,
    done_reason: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "created_at": _now_iso(),
        "response": chunk,
        "done": done,
    }
    if done_reason is not None:
        payload["done_reason"] = done_reason
    if total_duration_ns is not None:
        payload["total_duration"] = total_duration_ns
    return payload


def _generate_chat_payload(
    model_name: str,
    chunk: str,
    done: bool,
    total_duration_ns: Optional[int] = None,
    done_reason: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "created_at": _now_iso(),
        "message": {"role": "assistant", "content": chunk},
        "done": done,
    }
    if done_reason is not None:
        payload["done_reason"] = done_reason
    if total_duration_ns is not None:
        payload["total_duration"] = total_duration_ns
    return payload


def _openai_chat_completion_payload(
    model_name: str,
    content: str,
    created: int,
    finish_reason: str = "stop",
) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


def _openai_completion_payload(
    model_name: str,
    text: str,
    created: int,
    finish_reason: str = "stop",
) -> Dict[str, Any]:
    return {
        "id": f"cmpl-{uuid4().hex}",
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


def _normalize_prompt(prompt: Union[str, List[str]]) -> str:
    if isinstance(prompt, list):
        return "\n".join(prompt)
    return prompt


def _parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    tool_calls: List[Dict[str, Any]] = []

    def parse_args(raw: str) -> Dict[str, Any]:
        args: Dict[str, Any] = {}
        for key, value in re.findall(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", raw, re.DOTALL
        ):
            cleaned = value.strip()
            try:
                parsed = json.loads(cleaned)
            except Exception:
                parsed = cleaned
            args[key.strip()] = parsed
        if args:
            return args

        brace_start = raw.find("{")
        brace_end = raw.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = raw[brace_start : brace_end + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        match_path = re.search(r"(?:^|\n)\s*path\s*[:=]\s*(.+)", raw)
        if match_path:
            args["path"] = match_path.group(1).strip().strip("\"'")
        match_content = re.search(r"(?:^|\n)\s*content\s*[:=]\s*(.+)", raw, re.DOTALL)
        if match_content:
            args["content"] = match_content.group(1).strip()
        return args

    def repl(match: re.Match) -> str:
        inner = match.group(1)
        name = inner.split("<arg_key>", 1)[0].strip()
        args = parse_args(inner)
        tool_calls.append(
            {
                "id": f"call_{uuid4().hex}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
        return ""

    cleaned = re.sub(r"<tool_call>(.*?)</tool_call>", repl, text, flags=re.DOTALL)
    if "<tool_call>" in cleaned:
        head, tail = cleaned.split("<tool_call>", 1)
        repl_match = re.match(r"(.*)", tail, flags=re.DOTALL)
        if repl_match:
            repl(repl_match)
        cleaned = head
    if DEBUG_HTTP and tool_calls:
        for tc in tool_calls:
            args = tc.get("function", {}).get("arguments", "")
            logger.info(
                "Parsed tool_call name=%s args_len=%d",
                tc.get("function", {}).get("name"),
                len(args),
            )
    return cleaned.strip(), tool_calls


@app.middleware("http")
async def debug_http_middleware(request: Request, call_next):
    if not DEBUG_HTTP:
        return await call_next(request)

    request_body = await request.body()
    request._body = request_body
    logger.info(
        "HTTP request %s %s content-type=%s len=%d body=%s",
        request.method,
        request.url.path,
        request.headers.get("content-type"),
        len(request_body),
        _truncate_bytes(request_body, DEBUG_HTTP_MAX_BYTES),
    )

    response = await call_next(request)
    original_iterator = getattr(response, "body_iterator", None)

    async def body_stream():
        collected = b""
        total = 0
        if original_iterator is None:
            body = getattr(response, "body", b"") or b""
            total = len(body)
            collected = body[:DEBUG_HTTP_MAX_BYTES]
            if body:
                yield body
        elif hasattr(original_iterator, "__aiter__"):
            async for chunk in original_iterator:
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                total += len(chunk)
                if len(collected) < DEBUG_HTTP_MAX_BYTES:
                    remaining = DEBUG_HTTP_MAX_BYTES - len(collected)
                    collected += chunk[:remaining]
                yield chunk
        else:
            for chunk in original_iterator:
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                total += len(chunk)
                if len(collected) < DEBUG_HTTP_MAX_BYTES:
                    remaining = DEBUG_HTTP_MAX_BYTES - len(collected)
                    collected += chunk[:remaining]
                yield chunk

        logger.info(
            "HTTP response %s %s status=%s content-type=%s len=%d body=%s",
            request.method,
            request.url.path,
            response.status_code,
            response.headers.get("content-type"),
            total,
            _truncate_bytes(collected, DEBUG_HTTP_MAX_BYTES),
        )

    response.body_iterator = body_stream()
    return response


def _extract_text_from_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])
        if "content" in content:
            return str(content["content"])
        return json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if part is None:
                continue
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if "text" in part:
                    parts.append(str(part["text"]))
                elif "content" in part:
                    parts.append(str(part["content"]))
                elif part.get("type") in ("text", "input_text", "output_text") and "text" in part:
                    parts.append(str(part["text"]))
                else:
                    parts.append(json.dumps(part, ensure_ascii=True))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


def _normalize_responses_input(value: Any) -> List[ChatMessage]:
    if value is None:
        return [ChatMessage(role="user", content="")]
    if isinstance(value, str):
        return [ChatMessage(role="user", content=value)]
    if isinstance(value, dict):
        if "role" in value and "content" in value:
            return [
                ChatMessage(
                    role=str(value.get("role", "user")),
                    content=_extract_text_from_content(value.get("content")),
                )
            ]
        return [ChatMessage(role="user", content=_extract_text_from_content(value))]
    if isinstance(value, list):
        messages: List[ChatMessage] = []
        for item in value:
            if isinstance(item, dict) and "role" in item:
                messages.append(
                    ChatMessage(
                        role=str(item.get("role", "user")),
                        content=_extract_text_from_content(item.get("content")),
                    )
                )
            else:
                messages.append(ChatMessage(role="user", content=_extract_text_from_content(item)))
        return messages or [ChatMessage(role="user", content="")]
    return [ChatMessage(role="user", content=_extract_text_from_content(value))]


@app.get("/api/version")
async def api_version():
    return {"version": "0.1.0"}


@app.get("/api/tags")
async def api_tags():
    model_name = DEFAULT_MODEL_ID
    info = ModelInfo(
        name=model_name,
        modified_at=_now_iso(),
        size=0,
        digest="local",
        details={
            "format": "mlx",
            "family": "glm",
            "parameter_size": "unknown",
            "quantization_level": "4bit",
        },
    )
    return {"models": [info.model_dump()]}


@app.get("/v1/models")
async def openai_models():
    model_name = DEFAULT_MODEL_ID
    created = _now_unix()
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": created,
                "owned_by": "local",
            }
        ],
    }


@app.post("/api/generate")
async def api_generate(request: GenerateRequest):
    model_name = _get_model_name(request.model)
    params = _resolve_params(
        request.max_tokens, request.temperature, request.top_p, request.options
    )
    start = time.perf_counter_ns()
    output = _generate_text(request.prompt, model_name, params)
    text = _strip_prompt_output(output, request.prompt, "prompt")
    text = _apply_stop_sequences(text, request.stop)
    duration = time.perf_counter_ns() - start

    if not request.stream:
        payload = _generate_response_payload(
            model_name=model_name,
            chunk=text,
            done=True,
            total_duration_ns=duration,
            done_reason="stop",
        )
        return JSONResponse(payload)

    def stream() -> Iterable[bytes]:
        for chunk in _split_stream_chunks(text):
            payload = _generate_response_payload(
                model_name=model_name, chunk=chunk, done=False
            )
            yield (json.dumps(payload) + "\n").encode("utf-8")
        payload = _generate_response_payload(
            model_name=model_name,
            chunk="",
            done=True,
            total_duration_ns=duration,
            done_reason="stop",
        )
        yield (json.dumps(payload) + "\n").encode("utf-8")

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/chat")
async def api_chat(request: ChatRequest):
    model_name = _get_model_name(request.model)
    params = _resolve_params(
        request.max_tokens, request.temperature, request.top_p, request.options
    )
    _, tokenizer = _load_model(model_name)
    prompt = _build_chat_prompt(tokenizer, request.messages)
    prompt_tokens = _encode_chat_tokens(tokenizer, request.messages)

    start = time.perf_counter_ns()
    output = _generate_text(prompt, model_name, params, prompt_tokens=prompt_tokens)
    text = _strip_prompt_output(output, prompt, "assistant")
    text = _apply_stop_sequences(text, request.stop)
    duration = time.perf_counter_ns() - start

    if not request.stream:
        payload = _generate_chat_payload(
            model_name=model_name,
            chunk=text,
            done=True,
            total_duration_ns=duration,
            done_reason="stop",
        )
        return JSONResponse(payload)

    def stream() -> Iterable[bytes]:
        for chunk in _split_stream_chunks(text):
            payload = _generate_chat_payload(model_name=model_name, chunk=chunk, done=False)
            yield (json.dumps(payload) + "\n").encode("utf-8")
        payload = _generate_chat_payload(
            model_name=model_name,
            chunk="",
            done=True,
            total_duration_ns=duration,
            done_reason="stop",
        )
        yield (json.dumps(payload) + "\n").encode("utf-8")

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/v1/completions")
async def openai_completions(request: OpenAICompletionRequest):
    model_name = _get_model_name(request.model)
    params = _resolve_params(
        request.max_tokens, request.temperature, request.top_p, None
    )
    stop = _normalize_stop_sequences(request.stop)
    prompt = _normalize_prompt(request.prompt)

    output = _generate_text(prompt, model_name, params)
    text = _strip_prompt_output(output, prompt, "prompt")
    text = _apply_stop_sequences(text, stop)

    if not request.stream:
        payload = _openai_completion_payload(
            model_name=model_name,
            text=text,
            created=_now_unix(),
        )
        return JSONResponse(payload)

    def stream() -> Iterable[bytes]:
        completion_id = f"cmpl-{uuid4().hex}"
        created = _now_unix()
        for chunk in _split_stream_chunks(text):
            payload = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": chunk,
                        "logprobs": None,
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")

        final_payload = {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [
                {"index": 0, "text": "", "logprobs": None, "finish_reason": "stop"}
            ],
        }
        yield f"data: {json.dumps(final_payload)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def _openai_response_payload(model_name: str, text: str, created: int) -> Dict[str, Any]:
    response_id = f"resp_{uuid4().hex}"
    output = [
        {
            "id": f"msg_{uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }
    ]
    return {
        "id": response_id,
        "object": "response",
        "created": created,
        "model": model_name,
        "output": output,
    }


@app.post("/v1/responses")
@app.post("/responses")
async def openai_responses(request: OpenAIResponsesRequest):
    model_name = _get_model_name(request.model)
    params = _resolve_params(
        request.max_output_tokens, request.temperature, request.top_p, None
    )
    messages = _normalize_responses_input(request.input)
    _, tokenizer = _load_model(model_name)
    prompt = _build_chat_prompt(tokenizer, messages, tools=request.tools)
    prompt_tokens = _encode_chat_tokens(tokenizer, messages, tools=request.tools)

    output = _generate_text(prompt, model_name, params, prompt_tokens=prompt_tokens)
    text = _strip_prompt_output(output, prompt, "assistant")
    thinking_text, content_text = _split_thinking(text)
    content_text, tool_calls = _parse_tool_calls(content_text)
    created = _now_unix()

    if not request.stream:
        payload = _openai_response_payload(model_name=model_name, text=content_text, created=created)
        if tool_calls:
            payload["output"].append(
                {
                    "id": f"fc_{uuid4().hex}",
                    "type": "function_call",
                    "name": tool_calls[0]["function"]["name"],
                    "call_id": tool_calls[0]["id"],
                    "arguments": tool_calls[0]["function"]["arguments"],
                }
            )
        return JSONResponse(payload)

    def stream() -> Iterable[bytes]:
        response_id = f"resp_{uuid4().hex}"
        message_id = f"msg_{uuid4().hex}"
        created_at = _now_unix()
        created_event = {
            "type": "response.created",
            "response": {
                "id": response_id,
                "object": "response",
                "created": created_at,
                "model": model_name,
                "output": [],
            },
        }
        yield f"data: {json.dumps(created_event)}\n\n".encode("utf-8")

        if thinking_text:
            reasoning_item = {
                "type": "response.output_item.added",
                "response_id": response_id,
                "item": {"id": f"rs_{uuid4().hex}", "type": "reasoning", "summary": []},
            }
            yield f"data: {json.dumps(reasoning_item)}\n\n".encode("utf-8")
            for chunk in _split_stream_chunks(thinking_text):
                delta_event = {
                    "type": "response.reasoning_summary_part.added",
                    "response_id": response_id,
                    "part": {"type": "summary_text", "text": chunk},
                }
                yield f"data: {json.dumps(delta_event)}\n\n".encode("utf-8")

        message_item = {
            "type": "response.output_item.added",
            "response_id": response_id,
            "item": {"id": message_id, "type": "message", "role": "assistant", "content": []},
        }
        yield f"data: {json.dumps(message_item)}\n\n".encode("utf-8")

        for chunk in _split_stream_chunks(content_text):
            delta_event = {
                "type": "response.output_text.delta",
                "response_id": response_id,
                "delta": chunk,
            }
            yield f"data: {json.dumps(delta_event)}\n\n".encode("utf-8")

        done_event = {
            "type": "response.output_text.done",
            "response_id": response_id,
        }
        yield f"data: {json.dumps(done_event)}\n\n".encode("utf-8")

        if tool_calls:
            tool_item = {
                "type": "response.output_item.added",
                "response_id": response_id,
                "item": {
                    "id": f"fc_{uuid4().hex}",
                    "type": "function_call",
                    "name": tool_calls[0]["function"]["name"],
                    "call_id": tool_calls[0]["id"],
                    "arguments": tool_calls[0]["function"]["arguments"],
                },
            }
            yield f"data: {json.dumps(tool_item)}\n\n".encode("utf-8")

        completed_event = {
            "type": "response.completed",
            "response": {
                "id": response_id,
                "object": "response",
                "created": created_at,
                "model": model_name,
                "output": [
                    {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content_text}],
                    }
                ],
            },
        }
        if tool_calls:
            completed_event["response"]["output"].append(
                {
                    "id": f"fc_{uuid4().hex}",
                    "type": "function_call",
                    "name": tool_calls[0]["function"]["name"],
                    "call_id": tool_calls[0]["id"],
                    "arguments": tool_calls[0]["function"]["arguments"],
                }
            )
        yield f"data: {json.dumps(completed_event)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: OpenAIChatRequest):
    model_name = _get_model_name(request.model)
    max_tokens = _first_present(request.max_tokens, request.max_completion_tokens)
    params = _resolve_params(max_tokens, request.temperature, request.top_p, None)
    stop = _normalize_stop_sequences(request.stop)

    messages = [
        ChatMessage(role=msg.role, content=_extract_text_from_content(msg.content))
        for msg in request.messages
    ]
    _, tokenizer = _load_model(model_name)
    prompt = _build_chat_prompt(tokenizer, messages, tools=request.tools)
    prompt_tokens = _encode_chat_tokens(tokenizer, messages, tools=request.tools)

    output = _generate_text(prompt, model_name, params, prompt_tokens=prompt_tokens)
    text = _strip_prompt_output(output, prompt, "assistant")
    thinking_text, content_text = _split_thinking(text)
    content_text = _apply_stop_sequences(content_text, stop)
    content_text, tool_calls = _parse_tool_calls(content_text)

    if not request.stream:
        payload = _openai_chat_completion_payload(
            model_name=model_name,
            content=content_text,
            created=_now_unix(),
        )
        if thinking_text:
            payload["choices"][0]["message"]["reasoning_content"] = thinking_text
        if tool_calls:
            payload["choices"][0]["finish_reason"] = "tool_calls"
            payload["choices"][0]["message"]["tool_calls"] = tool_calls
            if not content_text:
                payload["choices"][0]["message"]["content"] = None
        return JSONResponse(payload)

    def stream() -> Iterable[bytes]:
        completion_id = f"chatcmpl-{uuid4().hex}"
        created = _now_unix()
        role_payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(role_payload)}\n\n".encode("utf-8")

        if thinking_text:
            for chunk in _split_stream_chunks(thinking_text):
                payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")

        for chunk in _split_stream_chunks(content_text):
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")

        include_usage = bool(
            request.stream_options and request.stream_options.get("include_usage")
        )
        finish_reason = "tool_calls" if tool_calls else "stop"
        final_delta: Dict[str, Any] = {}
        if tool_calls:
            final_delta["tool_calls"] = tool_calls
        final_payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": final_delta, "finish_reason": finish_reason}],
        }
        if include_usage:
            final_payload["usage"] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        yield f"data: {json.dumps(final_payload)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok"}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local MLX GLM server.")
    parser.add_argument(
        "--model",
        default=os.getenv("GLM_MODEL", DEFAULT_MODEL),
        help="Hugging Face model id (default: env GLM_MODEL or built-in default).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("GLM_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GLM_PORT", "11434")),
        help="Bind port (default: 11434).",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Download the model before starting the server.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume for model download (forces a fresh download).",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    global DEFAULT_MODEL
    if args.model:
        DEFAULT_MODEL = args.model
        os.environ["GLM_MODEL"] = args.model

    if args.preload:
        _preload_model(args.model, resume=not args.no_resume)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
