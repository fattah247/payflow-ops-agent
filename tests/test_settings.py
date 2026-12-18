import pytest

from payflow_ops_agent.settings import MissingSettingError, Settings


def load(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name in ("PAYFLOW_OPERATOR_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def test_defaults_point_at_local_payflow(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch)
    assert str(settings.payflow_base_url) == "http://localhost:8080/"
    assert settings.payflow_timeout_seconds == 10.0
    assert settings.payflow_max_retries == 3


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(
        monkeypatch,
        PAYFLOW_BASE_URL="http://payflow:9090",
        PAYFLOW_OPERATOR_KEY="key-1",
        ANTHROPIC_MODEL="model-from-env",
    )
    assert str(settings.payflow_base_url) == "http://payflow:9090/"
    assert settings.require_operator_key().get_secret_value() == "key-1"
    assert settings.require_model() == "model-from-env"


def test_secrets_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch, PAYFLOW_OPERATOR_KEY="key-1", ANTHROPIC_API_KEY="sk-1")
    assert "key-1" not in repr(settings)
    assert "sk-1" not in repr(settings)


def test_missing_model_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MissingSettingError, match="ANTHROPIC_MODEL"):
        load(monkeypatch).require_model()


def test_missing_operator_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MissingSettingError, match="PAYFLOW_OPERATOR_KEY"):
        load(monkeypatch).require_operator_key()


def test_rejects_a_zero_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        load(monkeypatch, PAYFLOW_TIMEOUT_SECONDS="0")
