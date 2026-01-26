#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path


def _parse_config(path: Path) -> dict:
    env = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if value.lower() in {"null", "none", "~"}:
            continue
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        value = value.replace("${HOME}", os.path.expanduser("~"))
        value = value.replace("$HOME", os.path.expanduser("~"))
        env[key] = value
    return env


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: scripts/run_config.py <config.yaml> [-- <uvicorn args>]")
        return 2

    config_path = Path(sys.argv[1])
    extra_args = []
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        extra_args = sys.argv[idx + 1 :]

    if not config_path.exists():
        print(f"Config not found: {config_path}")
        return 2

    env = _parse_config(config_path)
    host = env.pop("HOST", "127.0.0.1")
    port = env.pop("PORT", "11436")

    project_root = Path(__file__).resolve().parents[1]
    venv_python = project_root / ".venv" / "bin" / "python"
    python_bin = str(venv_python) if venv_python.exists() else sys.executable

    cmd = [
        python_bin,
        "-m",
        "uvicorn",
        "server:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    cmd.extend(extra_args)
    return subprocess.call(cmd, env={**os.environ, **env})


if __name__ == "__main__":
    raise SystemExit(main())
