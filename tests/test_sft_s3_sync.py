"""oi.train.sft.s3_sync must fail LOUDLY but never stop training (the E17 slip): a non-zero aws exit
or an exception prints `!!! S3-SYNC-FAILED ... (checkpoint step N)` to stderr and records FAILED in the host status
file (same format as ops/aws/host/oi-s3-sync.sh); a good sync prints nothing and leaves the status file alone.
No real aws call: subprocess.run is replaced by a stub."""

import subprocess
from types import SimpleNamespace

from oi.train import sft


def _stub(rc=0, exc=None):
    def run(cmd, **kw):
        assert cmd[:3] == ["aws", "s3", "sync"] and cmd[3].endswith("ckpt") and cmd[4] == "s3://b/train/tag/"
        if exc:
            raise exc
        return SimpleNamespace(returncode=rc)

    return run


def test_failed_sync_is_loud_and_sets_status(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(subprocess, "run", _stub(rc=1))
    st = tmp_path / "logs" / "S3-STATUS"
    st.parent.mkdir()
    ok = sft.s3_sync(tmp_path / "ckpt", "b", "train", "tag", step=50, status_file=st)
    err = capsys.readouterr().err
    assert ok is False
    assert err.startswith("!!! S3-SYNC-FAILED:") and "exited 1" in err and "(checkpoint step 50)" in err
    line = st.read_text()
    assert line.startswith("FAILED ") and " sft-checkpoint " in line and "(checkpoint step 50)" in line


def test_exception_is_loud_and_does_not_raise(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(subprocess, "run", _stub(exc=subprocess.TimeoutExpired("aws", 900)))
    ok = sft.s3_sync(
        tmp_path / "ckpt", "b", "train", "tag", step="final", status_file=tmp_path / "none" / "S3-STATUS"
    )
    err = capsys.readouterr().err
    assert (
        ok is False
        and "!!! S3-SYNC-FAILED:" in err
        and "TimeoutExpired" in err
        and "(checkpoint step final)" in err
    )
    assert not (tmp_path / "none").exists()  # no status folder (e.g. laptop): nothing written, nothing raised


def test_good_sync_is_quiet(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(subprocess, "run", _stub(rc=0))
    st = tmp_path / "logs" / "S3-STATUS"
    st.parent.mkdir()
    st.write_text("OK 2026-12-11T00:00:00Z sync detail\n")
    assert sft.s3_sync(tmp_path / "ckpt", "b", "train", "tag", step=100, status_file=st) is True
    assert capsys.readouterr().err == ""
    assert st.read_text().startswith("OK ")


def test_unwritable_status_file_is_loud_and_never_raises(monkeypatch, tmp_path, capsys):
    # S3-STATUS as a directory (IsADirectoryError) must not escape the on_save callback
    monkeypatch.setattr(subprocess, "run", _stub(rc=1))
    st = tmp_path / "logs" / "S3-STATUS"
    st.mkdir(parents=True)
    ok = sft.s3_sync(tmp_path / "ckpt", "b", "train", "tag", step=7, status_file=st)
    err = capsys.readouterr().err
    assert ok is False
    assert "!!! S3-SYNC-FAILED:" in err and "(checkpoint step 7)" in err
    assert "!!! S3-STATUS NOT WRITTEN:" in err and "IsADirectoryError" in err


def test_status_write_oserror_never_raises(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(subprocess, "run", _stub(rc=2))

    def boom(self, *a, **k):
        raise PermissionError("root-owned")

    monkeypatch.setattr(type(tmp_path), "write_text", boom)
    (tmp_path / "logs").mkdir()
    assert (
        sft.s3_sync(tmp_path / "ckpt", "b", "train", "tag", status_file=tmp_path / "logs" / "S3-STATUS")
        is False
    )
    assert "!!! S3-STATUS NOT WRITTEN:" in capsys.readouterr().err
