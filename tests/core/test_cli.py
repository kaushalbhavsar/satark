"""CLI smoke tests."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from satark.core.cli.app import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "satark" in result.stdout


def test_list_plugins() -> None:
    result = runner.invoke(app, ["list-plugins"])
    assert result.exit_code == 0
    assert "insider" in result.stdout


SAMPLE = str(Path(__file__).parents[2] / "examples" / "data" / "sample_insider.csv")


def test_threshold_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SATARK_RISK_THRESHOLD", "0.95")
    result = runner.invoke(app, ["analyze", "-d", SAMPLE])
    assert result.exit_code == 0
    assert "1 elevated (threshold=0.95)" in result.stdout
    result = runner.invoke(app, ["analyze", "-d", SAMPLE, "-t", "0.5"])
    assert "2 elevated (threshold=0.5)" in result.stdout


def test_no_explain() -> None:
    assert "due to" in runner.invoke(app, ["analyze", "-d", SAMPLE]).stdout
    result = runner.invoke(app, ["analyze", "-d", SAMPLE, "--no-explain"])
    assert result.exit_code == 0
    assert "due to" not in result.stdout


def test_bad_input_is_a_usage_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("user,usb_events\nalice,1\n", encoding="utf-8")
    for args in (["-p", "nope"], ["-d", str(tmp_path / "missing.csv")], ["-d", str(bad)]):
        assert runner.invoke(app, ["analyze", *args]).exit_code == 2
