import pytest

from payflow_ops_agent import __version__
from payflow_ops_agent.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"ops-agent {__version__}"


def test_no_arguments_succeeds() -> None:
    assert main([]) == 0
