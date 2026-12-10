"""Tests for compiling the archived portfolio without private experiment data."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_portfolio.py"
PUBLISHED = ROOT / "docs" / "portfolio"
OUTPUTS = {"REPORT.md", "evidence.json", "offline-frontier.svg", "http-load.svg"}


def run_build(cwd: Path, output: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--output-dir", str(output), *args],
        cwd=cwd,
        env={**os.environ, "MPLCONFIGDIR": str(cwd / "mpl")},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_portfolio_builds_without_raw_runs_and_keeps_deterministic_figures(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for target in (first, second):
        result = run_build(tmp_path, target)
        assert result.returncode == 0, result.stderr
        assert {file.name for file in target.iterdir()} == OUTPUTS
    for name in OUTPUTS:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    for name in ("REPORT.md", "evidence.json"):
        assert (first / name).read_text(encoding="utf-8") == (
            PUBLISHED / name
        ).read_text(encoding="utf-8")
    for name in ("offline-frontier.svg", "http-load.svg"):
        assert ElementTree.parse(first / name).getroot().tag.endswith("}svg")
    report = (first / "REPORT.md").read_text(encoding="utf-8")
    assert "| Standard | 16 | Fast | 0.00345 | 0.00166 |" in report
    assert "| Overload | 8 | 1,280 | 967 | 313 | 1,280 |" in report


def test_original_runs_recreate_the_archived_report(tmp_path):
    sources = json.loads((PUBLISHED / "sources.json").read_text())["reports"]
    runs = ROOT / "data" / "experiments"
    if any(not (runs / source["path"]).is_file() for source in sources.values()):
        pytest.skip(
            "The original run reports are optional for the portable portfolio build"
        )
    rebuilt, portable = tmp_path / "rebuilt", tmp_path / "portable"
    source_build = run_build(tmp_path, rebuilt, "--runs", str(runs))
    assert source_build.returncode == 0, source_build.stderr
    portable_build = run_build(tmp_path, portable)
    assert portable_build.returncode == 0, portable_build.stderr
    for name in OUTPUTS:
        assert (rebuilt / name).read_bytes() == (portable / name).read_bytes()


def test_changed_original_report_fails_before_writing_output(tmp_path):
    bad_runs = tmp_path / "runs"
    bad_runs.mkdir()
    (bad_runs / "m5-full-faiss.json").write_text("{}")
    out = tmp_path / "out"
    result = run_build(tmp_path, out, "--runs", str(bad_runs))
    assert result.returncode == 2
    assert "Report SHA-256 does not match pinned evidence" in result.stderr
    assert not out.exists()


def test_changed_compact_evidence_fails_before_write(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    manifest = (PUBLISHED / "sources.json").read_bytes()
    evidence = json.loads((PUBLISHED / "evidence.json").read_bytes())
    evidence["ann_items"] += 1
    (inputs / "sources.json").write_bytes(manifest)
    (inputs / "evidence.json").write_text(json.dumps(evidence))
    builder = runpy.run_path(str(SCRIPT))["build"]
    monkeypatch.setitem(builder.__globals__, "_SOURCE", inputs)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Portfolio evidence SHA-256"):
        builder(out)
    assert not out.exists()


def test_existing_output_is_left_untouched(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    preserved = output / "report.md"
    preserved.write_text("existing content")
    result = run_build(tmp_path, output)
    assert result.returncode == 2
    assert "Portfolio output already exists" in result.stderr
    assert preserved.read_text() == "existing content"
    assert list(output.iterdir()) == [preserved]
