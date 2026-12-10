"""Reject release builds whose source cannot match their recorded provenance."""

import subprocess

import pytest

from tools import build_release


@pytest.mark.parametrize("status,tag,expected", [
    (" M app.py\n", "head", "clean tagged checkout"),
    ("", "different-commit", "HEAD must match the release tag"),
])
def test_release_rejects_dirty_or_mismatched_source(monkeypatch, tmp_path, status, tag, expected):
    (tmp_path / "support").mkdir()
    (tmp_path / "support/version.py").write_text('__version__ = "1.4.2"\n')
    monkeypatch.setattr(build_release, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(build_release, "check_environment", lambda: None)
    calls = []
    def git(command, **kwargs):
        calls.append(command)
        if command == ["git", "rev-parse", "HEAD"]:
            return "head\n"
        if command == ["git", "status", "--porcelain"]:
            return status
        assert command == ["git", "rev-parse", "refs/tags/v1.4.2^{}"]
        return tag
    monkeypatch.setattr(build_release.subprocess, "check_output", git)
    with pytest.raises(RuntimeError, match=expected):
        build_release.main()
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize("missing,expected", [
    ("HEAD", "committed checkout"),
    ("refs/tags/v0.1.0^{}", "release tag v0.1.0 is missing"),
])
def test_release_reports_missing_commit_or_tag(monkeypatch, tmp_path, missing, expected):
    (tmp_path / "support").mkdir()
    (tmp_path / "support/version.py").write_text('__version__ = "0.1.0"\n')
    monkeypatch.setattr(build_release, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(build_release, "check_environment", lambda: None)

    def git(command, **kwargs):
        if command[-1] == missing:
            raise subprocess.CalledProcessError(128, command)
        return "" if command[1] == "status" else "head\n"

    monkeypatch.setattr(build_release.subprocess, "check_output", git)
    with pytest.raises(RuntimeError, match=expected):
        build_release.main()
    assert not (tmp_path / "build").exists()
