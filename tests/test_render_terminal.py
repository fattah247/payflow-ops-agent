"""scripts/render_terminal.py: real output to SVG, and never an SVG holding a key."""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "render_terminal.py"
# Called by name: the absolute interpreter path would hold the home folder, which is refused.
PYTHON = "python3"


@pytest.fixture
def render(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_terminal_under_test", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "text",
    [
        "PAYFLOW_API_KEY=pf_a_example_not_a_key",
        "x-api-key: sk-ant-api03-abcdefghijklmnop",
        "Authorization: Bearer abc123def456",
        "secret whsec_example_not_a_secret",
    ],
)
def test_key_shapes_are_found_and_never_echoed(render: ModuleType, text: str) -> None:
    found = render.find_secret(text)
    assert found is not None
    assert len(found) <= 9
    assert found not in ("pf_a_example_not_a_key", "whsec_example_not_a_secret")


@pytest.mark.parametrize("text", ["412 passed, 2 skipped", "Bearer", "the bearer of news", ""])
def test_ordinary_output_has_no_secret(render: ModuleType, text: str) -> None:
    assert render.find_secret(text) is None


def test_a_key_in_the_output_writes_nothing(
    render: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "shot.svg"
    code = "print('token: whsec_example_not_a_secret')"
    assert render.main([str(out), "--", PYTHON, "-c", code]) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "nothing written" in err
    assert "whsec_example_not_a_secret" not in err


def test_a_key_in_the_command_line_writes_nothing(render: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "shot.svg"
    argv = [str(out), "--", PYTHON, "-c", "print('ok')", "Bearer abc123"]
    assert render.main(argv) == 2
    assert not out.exists()


def test_renders_the_command_and_keeps_colours(render: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "shot.svg"
    code = "print('plain'); print('\\x1b[31mfailed\\x1b[0m')"
    assert render.main([str(out), "--title", "demo", "--", PYTHON, "-c", code]) == 0
    svg = out.read_text()
    assert svg.startswith("<svg")
    assert "demo" in svg
    assert "plain" in svg
    assert "failed" in svg
    plain = render.render_svg(["echo"], "plain\nfailed", title="demo")
    # rich gives each distinct colour its own CSS class; the red line adds one.
    assert len(set(re.findall(r"fill: #[0-9a-f]{6}", svg))) > len(
        set(re.findall(r"fill: #[0-9a-f]{6}", plain))
    )


def test_the_command_is_the_first_line(render: ModuleType) -> None:
    svg = render.render_svg(["make", "check"], "ok", title="t")
    assert svg.index("$&#160;make&#160;check") < svg.index(">ok<")
    assert "Generated with" not in svg


def test_this_machines_home_path_is_refused(render: ModuleType, tmp_path: Path) -> None:
    home = "/Users/someone"
    assert render.find_secret("see /Users/someone/project/.venv/x.py:10", home) == (
        "this machine's home path"
    )
    assert render.find_secret("see /Users/other/x.py", home) is None
    out = tmp_path / "shot.svg"
    code = "import pathlib; print(pathlib.Path.home() / 'project')"
    assert render.main([str(out), "--", PYTHON, "-c", code]) == 2
    assert not out.exists()


@pytest.mark.parametrize("title", ["key pf_a_example_not_a_key", "built in {home}/project"])
def test_a_key_or_home_path_in_the_title_writes_nothing(
    render: ModuleType, tmp_path: Path, title: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "shot.svg"
    shown_title = title.format(home=Path.home())
    assert render.main([str(out), "--title", shown_title, "--", PYTHON, "-c", "print('ok')"]) == 2
    assert not out.exists()
    assert "pf_a_example_not_a_key" not in capsys.readouterr().err
