# local-glm (mlx + Ollama-like API)

Run the mlx-accelerated GLM model behind an Ollama-style HTTP API, with
OpenAI-compatible endpoints for common tooling.

## Requirements

- macOS with Apple Silicon (MLX runtime).
- Python 3.12+ recommended.

## Features

- Ollama-style endpoints: `/api/generate`, `/api/chat`.
- OpenAI-compatible endpoints: `/v1/chat/completions`, `/v1/completions`,
  `/v1/responses`, `/v1/models`.
- Streaming responses with SSE or NDJSON depending on endpoint.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
export GLM_MODEL="mlx-community/GLM-4.7-Flash-4bit"
PORT=11434
uvicorn server:app --host 127.0.0.1 --port "$PORT"
```

If Ollama is already using `11434`, pick another port (example: `PORT=11435`).

If you want to pin a local snapshot path (to avoid new HF revisions changing
weights), set a public model id plus aliases so client requests keep working:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  GLM_MODEL=$HOME/.cache/huggingface/hub/models--mlx-community--GLM-4.7-Flash-4bit/snapshots/676381a524751b09cdd9c0977e26aca55fdf43d4 \
  GLM_MODEL_ID=mlx-community/GLM-4.7-Flash-4bit \
  GLM_MODEL_ALIASES=mlx-community/GLM-4.7-Flash-4bit,glm-4.7-flash:latest \
  uvicorn server:app --host 127.0.0.1 --port "$PORT"
```

You can also launch from a config YAML (flat key/value pairs) via:

```bash
python scripts/run_config.py configs/baseline.yaml
```

The first request will download the model into your Hugging Face cache. If you want
to pre-download it:

```bash
source .venv/bin/activate
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download mlx-community/GLM-4.7-Flash-4bit
```

CLI mode (choose model + preload before serving):

```bash
source .venv/bin/activate
python server.py --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit --preload --port 11434
```

Downloads resume by default; use `--no-resume` to force a fresh download.

## Register with pi

Add a provider entry in `~/.pi/agent/models.json` (OpenAI completions API):

```json
{
  "providers": {
    "local-server": {
      "baseUrl": "http://127.0.0.1:11434/v1",
      "apiKey": "local",
      "api": "openai-completions",
      "models": [
        {
          "id": "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",
          "name": "Qwen3 Coder 30B (Local)",
          "reasoning": false,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 32000,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

Restart pi after updating the file. If you want to use a different model, swap
the `id` and `name` fields.

## API examples

Generate:

```bash
curl -N http://127.0.0.1:${PORT:-11434}/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/GLM-4.7-Flash-4bit","prompt":"Write a haiku about macOS.","stream":true}'
```

Note: `/api/generate` returns the raw completion, which can include template
artifacts for chat-tuned models. Prefer `/api/chat` or `/v1/chat/completions`
for clean assistant content.

Chat:

```bash
curl -N http://127.0.0.1:${PORT:-11434}/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/GLM-4.7-Flash-4bit","messages":[{"role":"system","content":"You are concise."},{"role":"user","content":"Give me 3 bullet points about MLX."}],"stream":true}'
```

OpenAI-compatible chat (OpenAI `/v1/chat/completions`):

```bash
curl -N http://127.0.0.1:${PORT:-11434}/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/GLM-4.7-Flash-4bit","messages":[{"role":"user","content":"Say hello in one short sentence."}],"stream":false}'
```

OpenAI-compatible completion (OpenAI `/v1/completions`):

```bash
curl -N http://127.0.0.1:${PORT:-11434}/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/GLM-4.7-Flash-4bit","prompt":"Write a short greeting.","stream":false}'
```

OpenAI-compatible responses (OpenAI `/v1/responses`):

```bash
curl -N http://127.0.0.1:${PORT:-11434}/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/GLM-4.7-Flash-4bit","input":"Say hello in one short sentence.","stream":false}'
```

List models (OpenAI `/v1/models`):

```bash
curl -s http://127.0.0.1:${PORT:-11434}/v1/models
```

## pi harness (working config)

The pi harness worked using the OpenAI completions API type. Example
`~/.pi/agent/models.json` entry:

```json
{
  "providers": {
    "local-server": {
      "baseUrl": "http://127.0.0.1:11434/v1",
      "apiKey": "local",
      "api": "openai-completions",
      "models": [
        {
          "id": "mlx-community/GLM-4.7-Flash-4bit",
          "name": "GLM 4.7 Flash (Local)",
          "reasoning": false,
          "input": ["text"],
          "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
          "contextWindow": 32000,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

Note: pi's `openai-responses` payload currently includes newer fields like
`stream_options` and `store`, which this server may not fully honor yet. If you
see 422 errors, use `openai-completions` as shown above.

## Configuration

- `GLM_MODEL`: model id or local snapshot path (default `mlx-community/GLM-4.7-Flash-4bit`)
- `GLM_MODEL_ID`: public model id to report in `/api/tags` and `/v1/models`
  (default `mlx-community/GLM-4.7-Flash-4bit`)
- `GLM_MODEL_ALIASES`: comma-separated ids that map to `GLM_MODEL` (useful when
  clients send `glm-4.7-flash:latest` while you pin a local snapshot)
- `GLM_MAX_TOKENS`: max new tokens (default `256`)
- `GLM_TEMPERATURE`: default temperature (default `0.7`)
- `GLM_TOP_P`: default top-p (default `0.9`)
- `GLM_REP_PENALTY`: default repetition penalty (default `1.0`)
- `GLM_PREFILL_STEP_SIZE`: chunk size for prompt prefill (default `2048`)
- `GLM_KV_BITS`: enable KV cache quantization (unset by default)
- `GLM_KV_GROUP_SIZE`: KV cache group size when quantizing (default `64`)
- `GLM_KV_START`: start quantizing KV cache at this step (default `0`)
- `GLM_MAX_KV_SIZE`: cap KV cache size (unset by default)
- `GLM_PROMPT_CACHE_SIZE`: number of prompt cache entries to keep (default `0`, disabled)
- `GLM_PROMPT_CACHE_DEBUG`: log cache hits/misses when enabled (default `0`)
- `GLM_DEBUG_HTTP`: set to `1` to log request/response bodies (truncated).
- `GLM_DEBUG_HTTP_MAX_BYTES`: max bytes to log per body (default `2000`).

## Benchmarks (MLX vs Ollama)

Clean run (no servers running at start), single warmup request, then 3 prompts.
Endpoint: `/api/chat`, `stream=false`, `temperature=0`, `top_p=1`, `max_tokens=128`.

```text
Prompts:
1) Write a concise 120-150 word summary of how transformer attention works.
2) Provide 5 bullet points about MLX acceleration on Apple Silicon.
3) Explain in 3-4 sentences the tradeoffs of 4-bit quantization.

MLX (local server):
- Prompt 1: 2.33s, 54.9 tok/s
- Prompt 2: 2.03s, 63.0 tok/s
- Prompt 3: 2.01s, 63.8 tok/s
- Mean: 2.12s, 60.6 tok/s

Ollama (glm-4.7-flash:latest):
- Prompt 1: 2.74s, 46.4 tok/s
- Prompt 2: 2.45s, 51.8 tok/s
- Prompt 3: 2.48s, 51.2 tok/s
- Mean: 2.56s, 49.8 tok/s
```

Notes:
- MLX is faster after switching generation to `stream_generate` + list/join.
- If both MLX and Ollama run at once, MLX can slow down due to memory pressure.

## Tool Calls & Thinking Tags

When using `/v1/chat/completions` with `tools`, the model emits tool calls in the
GLM XML format (`<tool_call>...</tool_call>`). The server parses these and
returns OpenAI-style `tool_calls` in the response. The chat template also uses
`<think>...</think>` tags; the server preserves them in the assistant content so
agents can strip them if desired.
