"""Runtime settings, read from the environment and an optional `.env` file."""

from pydantic import Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingSettingError(RuntimeError):
    """A setting the requested command needs is not set."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    payflow_base_url: HttpUrl = HttpUrl("http://localhost:8080")
    payflow_operator_key: SecretStr | None = None
    payflow_timeout_seconds: float = Field(default=10.0, gt=0)
    payflow_max_retries: int = Field(default=3, ge=0, le=10)

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None

    def require_operator_key(self) -> SecretStr:
        if self.payflow_operator_key is None:
            raise MissingSettingError("PAYFLOW_OPERATOR_KEY is not set (see .env.example)")
        return self.payflow_operator_key

    def require_model(self) -> str:
        # The model is never hardcoded: it comes only from ANTHROPIC_MODEL.
        if not self.anthropic_model:
            raise MissingSettingError("ANTHROPIC_MODEL is not set (see .env.example)")
        return self.anthropic_model
