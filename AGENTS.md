# Repository Guidelines

## Project Structure & Module Organization
- `server.py` contains the FastAPI app and all API endpoints (Ollama-style and OpenAI-compatible).
- `requirements.txt` pins runtime dependencies.
- `README.md` documents setup, run instructions, and API examples.
- No dedicated `tests/` directory yet; add tests under `tests/` if introduced.

## Build, Test, and Development Commands
- `python3 -m venv .venv` creates a local virtual environment.
- `source .venv/bin/activate` activates the environment for installs and runs.
- `pip install -r requirements.txt` installs dependencies.
- `uvicorn server:app --host 127.0.0.1 --port 11434` runs the API server locally.
- `python -m py_compile server.py` is a quick sanity check for syntax errors.

## Coding Style & Naming Conventions
- Python code uses 4-space indentation and standard PEP 8 naming conventions.
- Prefer explicit, descriptive names for endpoints and helper functions.
- Keep request/response models in `server.py` near the related endpoints.
- No formatter or linter is enforced; keep changes small and readable.

## Testing Guidelines
- There is no formal test suite yet.
- If you add tests, use `pytest` and place files in `tests/` named like `test_*.py`.
- When adding new endpoints, include at least one minimal request/response test.

## Commit & Pull Request Guidelines
- No commit message convention is defined in this repository.
- For PRs, include a short description, the endpoints or files touched, and any local run notes.

## Configuration & Security Notes
- Model selection is driven by `GLM_MODEL` (default: `mlx-community/GLM-4.7-Flash-4bit`).
- `GLM_MODEL_ID` controls the public model id reported by `/api/tags` and `/v1/models`.
- `GLM_MODEL_ALIASES` maps request model ids to `GLM_MODEL` (useful when pinning a local snapshot).
- `GLM_PROMPT_CACHE_SIZE` enables LRU prompt-cache reuse (set > 0 to enable).
- The first run downloads model weights into the Hugging Face cache unless offline flags are set.
- The server binds to localhost only by default; avoid exposing it publicly without auth.
