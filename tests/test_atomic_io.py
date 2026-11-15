"""Atomic persistence under a transient Windows sharing violation."""
import errno
import json

import pytest

from hlhist import io


def denied(winerror=5):
    exc = PermissionError(errno.EACCES, "simulated destination lock")
    if winerror is not None:
        exc.winerror = winerror
    return exc


def test_transient_lock_keeps_old_file_and_reuses_fsynced_bytes(tmp_path, monkeypatch):
    dest = tmp_path / "checkpoint.json"
    dest.write_text('"old"', encoding="utf-8")
    replace = io.os.replace
    attempts, writes, pauses = [], [], []

    def writer(temp):
        writes.append(temp)
        with open(temp, "w", encoding="utf-8") as f:
            json.dump({"rng": [37, 9], "result": 1.25}, f)

    def locked(temp, target):
        assert json.loads(dest.read_text(encoding="utf-8")) == "old"
        attempts.append(temp)
        if len(attempts) < 3:
            raise denied(32)
        replace(temp, target)

    monkeypatch.setattr(io.os, "replace", locked)
    monkeypatch.setattr(io.time, "sleep", pauses.append)
    io._atomic(dest, writer)
    assert json.loads(dest.read_text(encoding="utf-8")) == {"rng": [37, 9], "result": 1.25}
    assert len(writes) == 1 and len(attempts) == 3 and len(set(attempts)) == 1
    assert pauses == [0.01, 0.02]
    assert not list(tmp_path.glob(".tmp_*"))


@pytest.mark.parametrize("winerror,n_attempts", [(5, 9), (None, 1)])
def test_permanent_or_unrelated_failure_is_raised_with_original_file_intact(
    tmp_path, monkeypatch, winerror, n_attempts
):
    dest = tmp_path / "checkpoint.json"
    dest.write_text('"old"', encoding="utf-8")
    attempts = []

    def locked(temp, target):
        attempts.append(temp)
        raise denied(winerror)

    monkeypatch.setattr(io.os, "replace", locked)
    monkeypatch.setattr(io.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        io.atomic_write_json({"new": True}, dest)
    assert len(attempts) == n_attempts
    assert dest.read_text(encoding="utf-8") == '"old"'
    assert not list(tmp_path.glob(".tmp_*"))
