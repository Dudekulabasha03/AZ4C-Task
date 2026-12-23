"""Runtime configuration for UC1: Invoice Exception Desk.

Reads all data paths and model credentials dynamically from environment variables
so that tests and the grader can override DATA_DIR or MOCK_SYSTEM_DIR cleanly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CODE_DIR: Path = Path(__file__).resolve().parent.parent
REPO_DIR: Path = CODE_DIR.parent


def load_env_file(path: Path | None = None) -> None:
    """Load KEY=value lines from code/.env. Variables already set take priority."""
    env_path = path or (CODE_DIR / ".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def get_data_dir() -> Path:
    """Return the root folder of the read-only data pack (DATA_DIR)."""
    raw = os.environ.get("DATA_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    return REPO_DIR.resolve()


def get_mock_system_dir() -> Path:
    """Return the folder where approved decisions and vendor hold emails are written."""
    raw = os.environ.get("MOCK_SYSTEM_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    return (REPO_DIR / "mock_system").resolve()


def get_out_dir() -> Path:
    """Return the runtime output folder (inside code/out, which is gitignored)."""
    raw = os.environ.get("OUT_DIR")
    if raw:
        path = Path(raw).expanduser().resolve()
    else:
        path = (CODE_DIR / "out").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_state_db_path() -> Path:
    """Return the SQLite path for persistent run checkpoints (HITL approvals)."""
    raw = os.environ.get("STATE_DB_PATH")
    if raw:
        path = Path(raw).expanduser().resolve()
    else:
        path = get_out_dir() / "state.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_traces_dir() -> Path:
    """Return the folder for per-run JSONL model/tool call trace logs."""
    path = get_out_dir() / "traces"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    api_key: str
    base_url: str
    models: tuple[str, ...]


def _normalize_groq_url(raw_url: str) -> str:
    url = raw_url.rstrip("/")
    if not url.endswith("/openai/v1"):
        url = f"{url}/openai/v1"
    return url


def _normalize_gemini_url(raw_url: str) -> str:
    url = raw_url.rstrip("/")
    if not url.endswith("/v1beta/openai"):
        url = f"{url}/v1beta/openai"
    return f"{url}/"


def get_available_providers() -> dict[str, ProviderSpec]:
    """Build provider specs strictly from the four env vars in .env.example."""
    load_env_file()
    providers: dict[str, ProviderSpec] = {}

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    groq_base = os.environ.get("GROQ_BASE_URL", "").strip()
    if groq_key and groq_base:
        providers["groq"] = ProviderSpec(
            name="groq",
            api_key=groq_key,
            base_url=_normalize_groq_url(groq_base),
            models=("openai/gpt-oss-120b", "llama-3.3-70b-versatile"),
        )

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_base = os.environ.get("GEMINI_BASE_URL", "").strip()
    if gemini_key and gemini_base:
        providers["gemini"] = ProviderSpec(
            name="gemini",
            api_key=gemini_key,
            base_url=_normalize_gemini_url(gemini_base),
            models=("gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"),
        )

    return providers


def get_role_model_chain(role: str) -> list[tuple[str, str]]:
    """Return ordered (provider, model) fallback chain for a given agent role.

    Uses different models/providers for orchestrator vs specialists to spread
    free-tier rate limits, and degrades gracefully if only one key is configured.
    """
    load_env_file()
    providers = get_available_providers()
    if not providers:
        return []

    is_orchestrator = role in ("orchestrator", "arbiter")
    override_var = "ORCHESTRATOR_MODEL" if is_orchestrator else "SPECIALIST_MODEL"
    override = os.environ.get(override_var, "").strip()

    chain: list[tuple[str, str]] = []
    if override:
        if ":" in override:
            p, m = override.split(":", 1)
            if p.strip() in providers and m.strip():
                chain.append((p.strip(), m.strip()))
        else:
            # Assign override to the preferred available provider matching the model name.
            if "gemini" in override.lower() and "gemini" in providers:
                chain.append(("gemini", override))
            elif "groq" in providers:
                chain.append(("groq", override))
            else:
                first = next(iter(providers))
                chain.append((first, override))

    if is_orchestrator:
        preferred_order = [
            ("groq", "openai/gpt-oss-120b"),
            ("gemini", "gemini-2.5-flash"),
            ("gemini", "gemini-3-flash-preview"),
            ("gemini", "gemini-3.1-flash-lite"),
            ("groq", "llama-3.3-70b-versatile"),
            ("gemini", "gemini-3.5-flash-lite"),
        ]
    else:
        preferred_order = [
            ("gemini", "gemini-3.5-flash-lite"),
            ("gemini", "gemini-3.1-flash-lite"),
            ("groq", "llama-3.3-70b-versatile"),
            ("gemini", "gemini-3-flash-preview"),
            ("gemini", "gemini-2.5-flash"),
            ("groq", "openai/gpt-oss-120b"),
        ]

    for item in preferred_order:
        if item[0] in providers and item not in chain:
            chain.append(item)

    return chain
