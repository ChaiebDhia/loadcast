"""CLI and report tests (synthetic data only; no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loadcast import cli, report


@pytest.fixture(scope="module")
def results_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run") / "results.json"
    code = cli.main(["run", "--source", "synthetic", "--n-synthetic", "3", "--out", str(out)])
    assert code == 0
    return out


def test_run_writes_strict_json(results_file: Path) -> None:
    doc = json.loads(results_file.read_text(encoding="utf-8"))
    assert doc["summary"]["n_buildings"] == 3 and doc["meta"]["dataset"].startswith("synthetic")
    assert doc["meta"]["command"].startswith("loadcast ")


def test_report_renders_every_section_from_the_json(results_file: Path, tmp_path: Path) -> None:
    md, figs = tmp_path / "RESULTS.md", tmp_path / "figs"
    assert (
        cli.main(
            ["report", "--results", str(results_file), "--out", str(md), "--figures", str(figs)]
        )
        == 0
    )
    text = md.read_text(encoding="utf-8")
    for heading in (
        "## 1. Point forecast accuracy",
        "## 2. Uncertainty",
        "## 3. Stress test",
        "## 4. Peak-day risk",
    ):
        assert heading in text
    assert "Hybrid (physics + boosting)" in text and "Wilson" in text
    names = {p.name for p in figs.iterdir()}
    assert names == {"accuracy.png", "coverage.png", "reliability.png", "example.png"}
    assert all((figs / n).stat().st_size > 5_000 for n in names)  # real images, not empty files


def test_report_numbers_match_the_json(results_file: Path) -> None:
    doc = json.loads(results_file.read_text(encoding="utf-8"))
    text = report.render_markdown(doc)
    hybrid = doc["summary"]["models"]["hybrid"]["cv_rmse"]
    assert f"{hybrid['mean']:.1f}" in text


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0 and "loadcast" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main([])  # a subcommand is required


def test_fetch_command_uses_the_verified_downloader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli.data, "fetch", lambda cache: [cache / "a", cache / "b"])
    assert cli.main(["fetch", "--cache", str(tmp_path)]) == 0
    assert "2 files verified" in capsys.readouterr().out
