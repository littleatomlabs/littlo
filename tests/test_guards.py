"""Tests for the Phase 2 guards (2026-12-02): the manifest writer refuses unknown/dirty code versions and unguarded
test-split manifests; the serving-setup label. Each guard has a refusal test (Phase 2 acceptance)."""

import json

import pytest

from oi.eval import manifest as mf

SHA = "0123456789abcdef0123456789abcdef01234567"


def _m(run_id="E10-infra-x-20261202-1000", split="dev", **kw):
    m = mf.build_manifest(run_id, "infra", {"split": split}, "rev", {}, {}, {}, {}, {"f1": 1.0})
    m.update(kw)
    return m


def test_git_sha_prefers_env_then_stamp(tmp_path, monkeypatch):
    monkeypatch.setenv("OI_GIT_SHA", SHA)
    assert mf.git_sha(tmp_path) == SHA
    monkeypatch.delenv("OI_GIT_SHA")
    (tmp_path / ".oi_git_sha").write_text("b" * 40 + "\n")
    assert mf.git_sha(tmp_path) == "b" * 40
    (tmp_path / ".oi_git_sha").unlink()
    assert mf.git_sha(tmp_path) == "unknown"  # not a git checkout, no stamp


@pytest.mark.parametrize("bad", ["unknown", "", SHA + "-dirty", "abc123"])
def test_writer_refuses_bad_sha_for_ledger_runs(tmp_path, monkeypatch, bad):
    monkeypatch.delenv("OI_GIT_SHA", raising=False)
    with pytest.raises(ValueError, match="git_sha"):
        mf.write_manifest(_m(git_sha=bad), tmp_path / "runs" / "manifests")
    # a smoke run that will never be a ledger row may still be written
    assert mf.write_manifest(_m(git_sha=bad), tmp_path / "runs" / "manifests", ledger=False).exists()


def test_writer_accepts_clean_sha(tmp_path):
    assert mf.write_manifest(_m(git_sha=SHA), tmp_path / "runs" / "manifests").exists()


def test_test_split_needs_guard_receipt(tmp_path):
    runs = tmp_path / "runs"
    rid = "E11-infra-final-a-20261202-1000"
    with pytest.raises(ValueError, match="test_guard"):
        mf.write_manifest(_m(rid, "test", git_sha=SHA), runs / "manifests")
    with pytest.raises(FileNotFoundError):
        mf.receipt_field("final-a", runs)
    (runs / "test_guard").mkdir(parents=True)
    (runs / "test_guard" / "final-a.json").write_text(json.dumps({"agent": "infra", "run_tag": "final-a"}))
    field = mf.receipt_field("final-a", runs)
    # tampered receipt -> refused
    m = _m(rid, "test", git_sha=SHA, test_guard={**field, "receipt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="does not match"):
        mf.write_manifest(m, runs / "manifests")
    # receipt for another run tag -> refused
    with pytest.raises(ValueError, match="run_tag"):
        mf.write_manifest(
            _m("E11-infra-other-20261202-1000", "test", git_sha=SHA, test_guard=field), runs / "manifests"
        )
    assert mf.write_manifest(_m(rid, "test", git_sha=SHA, test_guard=field), runs / "manifests").exists()


def test_serving_label():
    ref = {"gpu": "NVIDIA L40S", "usd_per_h": 1.861}
    srv = {"engine": "vllm", "batching": "offline_batch", "enforce_eager": False}
    assert mf.serving_setup_label(ref, srv) == "reference"
    lab = mf.serving_setup_label({"gpu": "NVIDIA A10G", "usd_per_h": 1.212}, srv)
    assert lab.startswith("debug:") and "gpu=" in lab and "usd_per_h=" in lab
    assert mf.serving_setup_label(ref, {**srv, "enforce_eager": True}).startswith("debug:enforce_eager")
