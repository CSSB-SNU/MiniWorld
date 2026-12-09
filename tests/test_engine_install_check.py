"""Prevent the old patch stack from silently rewriting a consolidated engine."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "engine_install_check",
    Path(__file__).resolve().parents[1] / "scripts/check_engine_install.py",
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_foldjet_engine_1x_checks_the_files(tmp_path):
    """foldjet-engine numbers from 1.0.0: only the file check applies."""
    with pytest.raises(RuntimeError, match="incomplete engine installation"):
        checker.check_installation(tmp_path, "1.0.1", {}, "a" * 40)


def test_wrong_pinned_revision_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="revision mismatch"):
        checker.check_installation(
            tmp_path,
            "1.0.1",
            {"vcs_info": {"commit_id": "b" * 40}},
            "a" * 40,
        )


def test_incomplete_new_engine_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="incomplete engine installation"):
        checker.check_installation(tmp_path, "1.0.1", {}, "a" * 40)


def test_installed_engine_contains_required_files():
    if importlib.util.find_spec("foldjet_engine") is None:
        pytest.skip("foldjet_engine is not installed")
    checker.check_installation(checker.engine_package_dir(), "1.0.1", {}, "a" * 40)
