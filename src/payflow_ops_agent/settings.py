"""Runtime settings, read from the environment and an optional `.env` file."""

from pathlib import Path

from pydantic import Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

API_KEY_MIN_LENGTH = 16


class MissingSettingError(RuntimeError):
    """A setting the requested command needs is not set."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    payflow_base_url: HttpUrl = HttpUrl("http://localhost:8080")
    payflow_api_key: SecretStr | None = None
    payflow_timeout_seconds: float = Field(default=10.0, gt=0)
    payflow_max_retries: int = Field(default=3, ge=0, le=10)

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None

    # Per-run guardrails. Eight tool calls is the ceiling, not just the default.
    agent_max_tool_calls: int = Field(default=8, ge=1, le=8)
    agent_max_total_tokens: int = Field(default=200_000, gt=0)
    agent_max_cost_usd: float = Field(default=1.0, gt=0)
    agent_max_output_tokens: int = Field(default=16_000, gt=0)
    trace_dir: Path = Path("traces")

    # `ops-agent serve`: it won't start without a key, and it listens on this machine only.
    # Checked in require_ops_agent_api_key: a field constraint would echo the key in its error.
    ops_agent_api_key: SecretStr | None = None
    ops_agent_api_allow_proposals: bool = False
    ops_agent_api_host: str = "127.0.0.1"
    ops_agent_api_port: int = Field(default=8000, ge=1, le=65535)
    # Set by the Docker image, where binding 0.0.0.0 is intended: the host decides what's published.
    ops_agent_in_container: bool = False

    # `ops-agent mcp`: the client's model drives the session, so it gets its own call limit.
    mcp_max_tool_calls: int = Field(default=50, ge=1, le=1000)

    # Runbook retrieval: PayFlow's docs at a pinned commit, embedded locally, stored in the
    # agent's own pgvector database.
    payflow_docs_dir: Path | None = None
    payflow_docs_commit: str = Field(default="75067db", pattern=r"^[0-9a-fA-F]{7,40}$")
    runbook_database_url: SecretStr | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    def require_docs_dir(self) -> Path:
        if self.payflow_docs_dir is None:
            raise MissingSettingError("PAYFLOW_DOCS_DIR is not set (see .env.example)")
        return self.payflow_docs_dir

    def require_runbook_database_url(self) -> str:
        if self.runbook_database_url is None:
            raise MissingSettingError("RUNBOOK_DATABASE_URL is not set (see .env.example)")
        return self.runbook_database_url.get_secret_value()

    def require_api_key(self) -> SecretStr:
        if self.payflow_api_key is None:
            raise MissingSettingError("PAYFLOW_API_KEY is not set (see .env.example)")
        return self.payflow_api_key

    def require_ops_agent_api_key(self) -> SecretStr:
        if self.ops_agent_api_key is None:
            raise MissingSettingError(
                "OPS_AGENT_API_KEY is not set (see .env.example); the API won't start without it"
            )
        if len(self.ops_agent_api_key.get_secret_value()) < API_KEY_MIN_LENGTH:
            raise MissingSettingError(
                f"OPS_AGENT_API_KEY is shorter than {API_KEY_MIN_LENGTH} characters"
            )
        return self.ops_agent_api_key

    def require_model(self) -> str:
        # The model is never hardcoded: it comes only from ANTHROPIC_MODEL.
        if not self.anthropic_model:
            raise MissingSettingError("ANTHROPIC_MODEL is not set (see .env.example)")
        return self.anthropic_model
