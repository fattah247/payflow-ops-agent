import pytest

from payflow_ops_agent.settings import MissingSettingError, Settings


def load(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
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
        PAYFLOW_API_KEY="key-1",
        ANTHROPIC_MODEL="model-from-env",
    )
    assert str(settings.payflow_base_url) == "http://payflow:9090/"
    assert settings.require_api_key().get_secret_value() == "key-1"
    assert settings.require_model() == "model-from-env"


def test_secrets_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load(monkeypatch, PAYFLOW_API_KEY="key-1", ANTHROPIC_API_KEY="sk-1")
    assert "key-1" not in repr(settings)
    assert "sk-1" not in repr(settings)


def test_missing_model_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MissingSettingError, match="ANTHROPIC_MODEL"):
        load(monkeypatch).require_model()


def test_missing_api_key_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MissingSettingError, match="PAYFLOW_API_KEY"):
        load(monkeypatch).require_api_key()


def test_rejects_a_zero_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        load(monkeypatch, PAYFLOW_TIMEOUT_SECONDS="0")


def test_agent_limits_default_to_the_spec() -> None:
    settings = Settings(_env_file=None)
    assert settings.agent_max_tool_calls == 8
    assert settings.agent_max_cost_usd == 1.0
    assert str(settings.trace_dir) == "traces"


def test_tool_call_limit_cannot_exceed_eight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_TOOL_CALLS", "9")
    with pytest.raises(ValueError, match="less than or equal to 8"):
        Settings(_env_file=None)


@pytest.mark.parametrize("commit", ["abc", "75067d", "main", "75067dbX"])
def test_the_docs_commit_must_be_a_sha_of_at_least_7_characters(
    monkeypatch: pytest.MonkeyPatch, commit: str
) -> None:
    monkeypatch.setenv("PAYFLOW_DOCS_COMMIT", commit)
    with pytest.raises(ValueError, match="payflow_docs_commit"):
        Settings(_env_file=None)


def test_a_full_docs_commit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAYFLOW_DOCS_COMMIT", "75067dbc4dc1" + "0" * 28)
    assert len(Settings(_env_file=None).payflow_docs_commit) == 40
