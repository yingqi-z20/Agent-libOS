from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from rich.text import Text

from agent_libos.api import cli
from agent_libos.config import DEFAULT_CONFIG


def _terminal(monkeypatch, *, stdin: bool, stdout: bool) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: stdin)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout)


def test_empty_interactive_cli_opens_current_project(monkeypatch) -> None:
    _terminal(monkeypatch, stdin=True, stdout=True)
    monkeypatch.setattr(sys, "argv", ["agent-libos"])
    monkeypatch.setattr(cli, "load_config_from_project_root", lambda: DEFAULT_CONFIG)
    launch = Mock()
    monkeypatch.setattr("agent_libos.api.tui.launch", launch)
    cli.main()
    launch.assert_called_once_with(
        Path("."), config=DEFAULT_CONFIG, db=None, module_manifests=[],
        trusted_modules=[], trusted_module_sha256=[],
    )


def test_explicit_tui_forwards_host_launch_options(monkeypatch, tmp_path) -> None:
    _terminal(monkeypatch, stdin=True, stdout=True)
    load_config = Mock(return_value=DEFAULT_CONFIG)
    monkeypatch.setattr(cli, "load_config_file", load_config)
    launch = Mock()
    monkeypatch.setattr("agent_libos.api.tui.launch", launch)
    cli.main([
        "--db", ":memory:", "--config", "host.yaml",
        "--module-manifest", "one.yaml", "--module-manifest", "two.yaml",
        "--trusted-module", "first", "--trusted-module-sha256", "second",
        "tui", str(tmp_path),
    ])
    load_config.assert_called_once_with("host.yaml")
    launch.assert_called_once_with(
        tmp_path, config=DEFAULT_CONFIG, db=":memory:",
        module_manifests=["one.yaml", "two.yaml"], trusted_modules=["first"],
        trusted_module_sha256=["second"],
    )


@pytest.mark.parametrize("stdin,stdout", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("argv", [[], ["tui"]])
def test_noninteractive_cli_reports_usage(monkeypatch, capsys, stdin, stdout, argv) -> None:
    _terminal(monkeypatch, stdin=stdin, stdout=stdout)
    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2
    assert "usage: agent-libos" in Text.from_ansi(capsys.readouterr().err).plain


def test_tui_help_is_available_without_a_terminal(monkeypatch, capsys) -> None:
    _terminal(monkeypatch, stdin=False, stdout=False)
    with pytest.raises(SystemExit) as exit_status:
        cli.main(["tui", "--help"])
    assert exit_status.value.code == 0
    assert "Project directory" in capsys.readouterr().out
