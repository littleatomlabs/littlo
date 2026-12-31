"""test_e25.py — E25 release build: the parts that need no GPU, torch or model (spec, refusals, checks).

Why these: they are the rules that decide what ships (prereg/E25-fatura2-release-build.yaml) and the record formats the
independent G3 check reads, so each is pinned by a test before the AWS run.
"""

from __future__ import annotations

import argparse
import json

import pytest

from oi.e25 import infer, merge, score, spec


def test_tolerances_and_references_come_from_the_prereg():
    assert spec.tolerance("E25-M") == 0.005
    assert spec.tolerance("E25-Q8") == 0.01
    assert spec.tolerance("E25-Q4") == 0.03
    assert spec.reference("a-v1-f")["dev_f1"] == 0.985395666322724
    for a in spec.ADAPTERS:
        r = spec.reference(a)
        m = json.loads((spec.CODE_ROOT / r["manifest"]).read_text())
        assert m["metrics"]["official"]["f1"]["value"] == r["dev_f1"]


def test_model_keys_are_the_prereg_nine():
    keys = {spec.model_key(a, s) for a in spec.ADAPTERS for s in spec.ARTEFACTS}
    assert keys == set(spec.prereg()["models"])
    assert spec.split_model_key("a-v1-f-gguf-q8_0") == ("a-v1-f", "gguf-q8_0")
    with pytest.raises(KeyError):
        spec.model_key("a-v1-f", "gguf-q2_k")


def test_pinned_adapter_hashes_cover_the_merge_inputs():
    for a in spec.ADAPTERS:
        h = spec.expected_hashes(a)
        assert set(spec.MERGE_INPUTS) <= set(h), a
        assert all(len(v) == 64 for v in h.values())
    assert spec.expected_hashes("a-v1-f")["adapter_model.safetensors"].startswith("aa72fe01")


def test_verify_adapter(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    good = {n: spec.sha256_file(tmp_path / n) for n in spec.MERGE_INPUTS}
    assert spec.verify_adapter("a-v1-f", tmp_path, good) == []
    assert spec.verify_adapter("a-v1-f", tmp_path, {**good, "adapter_model.safetensors": "0" * 64})
    assert spec.verify_adapter("a-v1-f", tmp_path, {"adapter_config.json": good["adapter_config.json"]})


def test_precheck_sample_is_3_per_dev_template_in_split_order():
    ids = spec.precheck_ids()
    assert len(ids) == 21
    dev = json.loads((spec.CODE_ROOT / "oi/data/splits/fatura_official_v1.json").read_text())["dev"]
    assert all(i in dev for i in ids)
    assert ids[:3] == dev[:3]
    assert len({i.split("_Instance")[0] for i in ids}) == 7


def test_record_formats_match_g3_check():
    assert spec.gate_file_rel("E25-Q8", "a-v1-f") == (
        "experiments/E25-fatura2-release-build/gates/gate-E25-Q8-a-v1-f.json"
    )
    assert spec.rule_ref("E25-Q8") == "prereg/E25-fatura2-release-build.yaml#gates.E25-Q8"
    from datetime import datetime

    from oi.eval.manifest import make_run_id

    rid = make_run_id(25, "train", spec.run_slug("a-v1-f-gguf-q8_0"), now=datetime(2026, 12, 17, 10, 30))
    assert rid == "E25-train-a-v1-f-gguf-q8_0-dev-20261217-1030"


def _ns(**kw):
    d = dict(
        kind="precheck",
        model="a-v1-f-gguf-q8_0",
        engine="llama",
        dry_run=False,
        limit=0,
        b_no_config_fault="",
        llama_bin="/x",
    )
    d.update(kw)
    return argparse.Namespace(**d)


def test_infer_refusals():
    infer.check_args(_ns())
    for bad in (
        _ns(engine="vllm"),  # a GGUF is scored with llama-server
        _ns(model="a-v1-f-merged-bf16", engine="llama"),
        _ns(model="a-v1-f-merged-bf16", engine="hf"),  # hf only in a dry-run
        _ns(limit=5),  # limit only in a dry-run
        _ns(b_no_config_fault="why"),  # the prereg n16 flag belongs to a gated run
        _ns(llama_bin=None),
        _ns(model="a-v1-f-gguf-q2_k"),
    ):
        with pytest.raises((SystemExit, KeyError)):
            infer.check_args(bad)
    infer.check_args(_ns(model="a-v1-f-merged-bf16", engine="hf", dry_run=True, limit=5))


def test_stop_check():
    c = infer.stop_check([248044, 248046, 248063], [248046])
    assert c["covers"] and not c["strict_equal"] and c["extra"] == [248044, 248063]
    assert not infer.stop_check([248044], [248046])["covers"]
    assert infer.stop_check([100257, 100265], [100265, 100257])["strict_equal"]


def test_score_verdicts_and_q4_needs_q8():
    assert score.verdict("E25-M", 0.005, None) == ("pass", True)
    assert score.verdict("E25-M", 0.0050001, None) == ("fail", False)
    assert score.verdict("E25-Q8", 0.01, None) == ("pass", True)
    assert score.verdict("E25-Q4", 0.02, True) == ("pass", True)
    assert score.verdict("E25-Q4", 0.02, False) == (
        "pass",
        False,
    )  # passes its bound, does not ship without Q8
    assert score.verdict("E25-Q4", 0.031, True) == ("fail", False)


def test_score_refuses_dry_or_partial_runs():
    ok = {
        "schema": "e25_infer_v1",
        "kind": "gated",
        "split": "dev",
        "n_docs": 1400,
        "limit": 0,
        "engine": {"engine": "llama-server"},
        "dry_run": False,
    }
    assert score.check_infer(ok, False) == []
    assert score.check_infer({**ok, "engine": {"engine": "hf-dryrun"}}, False)
    assert score.check_infer({**ok, "dry_run": True}, False)
    assert score.check_infer({**ok, "n_docs": 28, "limit": 28}, False)
    assert score.check_infer({**ok, "kind": "precheck"}, False)
    assert score.check_infer({**ok, "n_docs": 28, "limit": 28, "dry_run": True}, True) == []


def test_not_carried_counts_qwen_vision_and_mtp():
    base = [
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.fc.weight",
        "lm_head.weight",
    ]
    merged = ["model.layers.0.mlp.up_proj.weight", "lm_head.weight"]
    assert merge.not_carried(base, merged) == {"model.visual": 1, "mtp.fc": 1}


def test_merge_dry_run_flags_refused_on_a_real_merge():
    """The tiny-model hashes and LoRA count are accepted only with --dry-run."""
    import pytest

    from oi.e25.merge import parse

    base = ["a-v1-f", "--base-dir", "b", "--adapter-dir", "d", "--out", "o"]
    for extra in (["--hashes-json", "h.json"], ["--expect-lora", "8"]):
        with pytest.raises(SystemExit, match="dry-run only"):
            parse(base + extra)
        assert parse(base + extra + ["--dry-run"]).dry_run


def test_gated_needs_the_prechecked_artefact():
    """A gated run pairs only with a pre-check of the byte-identical artefact."""
    from oi.e25.infer import same_artefact

    f = {"sha256": "a" * 64}
    d = {
        "sha256": "i",
        "files": [{"name": "x.safetensors", "sha256": "1"}, {"name": "i.json", "sha256": "i"}],
    }
    assert same_artefact(f, dict(f)) and same_artefact(d, {**d, "files": list(reversed(d["files"]))})
    assert not same_artefact(f, {"sha256": "b" * 64})
    assert not same_artefact(d, {**d, "files": [{"name": "x.safetensors", "sha256": "2"}, d["files"][1]]})


# --- artefact_git_sha (16 Dec): the run resumed on newer code after the merge, so the manifest records the
# sha that BUILT the artefact (merge.json / gguf.json) beside the inference sha ---


def test_artefact_git_sha_comes_from_the_build_record_of_these_bytes(tmp_path):
    from oi.e25.score import artefact_git_sha, build_record_path

    gated = tmp_path / "e25" / "a-v1-f-gguf-q8_0" / "gated"
    assert build_record_path(gated, "a-v1-f", "gguf") == tmp_path / "e25" / "a-v1-f" / "gguf.json"
    assert build_record_path(gated, "a-v1-f", "merged") == tmp_path / "e25" / "a-v1-f" / "merge.json"
    art = {"kind": "gguf", "sha256": "a" * 64}
    gguf = {"schema": "e25_gguf_v1", "git_sha": "4d833fc" + "0" * 33, "files": {"Q8_0": {"sha256": "a" * 64}}}
    assert artefact_git_sha(gguf, art) == ("4d833fc" + "0" * 33, [])
    sha, bad = artefact_git_sha({**gguf, "files": {"Q8_0": {"sha256": "b" * 64}}}, art)
    assert any("does not list this artefact's sha256" in b for b in bad)
    sha, bad = artefact_git_sha({**gguf, "git_sha": "unknown"}, art)
    assert sha is None and any("40-character" in b for b in bad)
    # a missing sha256 on both sides never matches
    bad = artefact_git_sha({**gguf, "files": {"Q8_0": {}}}, {"kind": "gguf"})[1]
    assert any("64 hex" in b for b in bad) and any("does not list" in b for b in bad)
    # merged = every file (name, sha256), not just the index file
    shards = [
        {"name": "model.safetensors.index.json", "sha256": "a" * 64},
        {"name": "m-1.safetensors", "sha256": "1" * 64},
    ]
    merged = {"kind": "merged", "sha256": "a" * 64, "files": shards}
    merge = {"schema": "e25_merge_v1", "git_sha": "1" * 40, "files": list(reversed(shards))}
    assert artefact_git_sha(merge, merged) == ("1" * 40, [])
    other = [shards[0], {"name": "m-1.safetensors", "sha256": "2" * 64}]  # same index, other shard bytes
    assert any("differ" in b for b in artefact_git_sha({**merge, "files": other}, merged)[1])
    assert any("differ" in b for b in artefact_git_sha({**merge, "files": shards[:1]}, merged)[1])
    assert any("differ" in b for b in artefact_git_sha(merge, {**merged, "files": []})[1])
    assert any("differ" in b for b in artefact_git_sha({**merge, "files": []}, {**merged, "files": []})[1])
    assert artefact_git_sha({**gguf, "schema": "x"}, art)[1]
