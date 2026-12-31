"""test_e25_rename.py — oi/e25/rename.py: the rename record must prove a names-only change, or the cards refuse it.

Why: the cards and the S8 check trust the record to map a gated GGUF / S7-tested Modelfile to the renamed file that
ships. Each refusal below is one way a wrong record could slip through: a changed tensor, another KV changed, a record
for another file, a wrong new name, a Modelfile whose TEMPLATE or PARAMETER lines moved.
"""

import copy
import hashlib

import pytest

from oi.e25 import ollama, rename

AD, Q = "a-v1-f", "Q8_0"
NEW = ollama.gguf_name(AD, Q)
GATED = {"file": rename.old_name(NEW), "bytes": 100, "sha256": "a" * 64}


def _rec() -> dict:
    stem = NEW[: -len(f"-{Q}.gguf")]
    return {
        "gguf": {
            AD: {
                Q: {
                    "ok": True,
                    "old": dict(GATED),
                    "new": {"file": NEW, "bytes": 100, "sha256": "b" * 64},
                    "kv_changed": {"general.name": [rename.old_name(stem), stem]},
                    "tensor_info_sha256": ["c" * 64, "c" * 64],
                    "data_sha256": ["d" * 64, "d" * 64],
                    "data_bytes": [50, 50],
                    "tensor_list_equal": True,
                    "tensor_list_sha256": ["e" * 64, "e" * 64],
                    "identity_sha256": "a" * 64,
                }
            }
        }
    }


def test_names():
    assert NEW.startswith("Littlo-Invoice-FATURA2-9B-v1.0")
    assert rename.old_name(NEW).startswith("Atomlet-Invoice-FATURA2-9B-v1.0")
    assert rename.old_ollama_name(AD, Q) == "littleatomlabs/atomlet-invoice-fatura2-9b:q8_0"


def test_gguf_entry_accepts_a_proven_rename():
    assert rename.gguf_entry(AD, Q, GATED, _rec())["sha256"] == "b" * 64


@pytest.mark.parametrize(
    "path, value",
    [
        (("ok",), False),
        (("data_sha256",), ["d" * 64, "e" * 64]),
        (("tensor_info_sha256",), ["c" * 64, "f" * 64]),
        (("data_bytes",), [50, 51]),
        (("tensor_list_equal",), False),
        (("tensor_list_sha256",), ["e" * 64, "f" * 64]),
        (("identity_sha256",), "0" * 64),
        (("kv_changed",), {"general.name": ["x", "y"]}),
        (("old", "sha256"), "9" * 64),
        (("new", "file"), "Other.gguf"),
    ],
)
def test_gguf_entry_refuses(path, value):
    r = copy.deepcopy(_rec())
    e = r["gguf"][AD][Q]
    for k in path[:-1]:
        e = e[k]
    e[path[-1]] = value
    with pytest.raises(ValueError):
        rename.gguf_entry(AD, Q, GATED, r)


def test_gguf_entry_refuses_another_kv_change():
    r = copy.deepcopy(_rec())
    r["gguf"][AD][Q]["kv_changed"]["general.file_type"] = [7, 15]
    with pytest.raises(ValueError):
        rename.gguf_entry(AD, Q, GATED, r)


OLD_MF = f'''# Modelfile for Atomlet-Invoice-FATURA2-9B-v1.0
FROM ./{rename.old_name(NEW)}
TEMPLATE """{{{{ .Prompt }}}}"""
PARAMETER temperature 0
PARAMETER stop "<|end|>"
LICENSE """Atomlet notice"""
'''
MF = rename.new_text(OLD_MF)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _mrec(shipped: str) -> dict:
    return {
        "modelfile": {
            AD: {Q: {"tested_text": OLD_MF, "tested_sha256": _sha(OLD_MF), "shipped_sha256": _sha(shipped)}}
        }
    }


def test_modelfile_chain_holds(tmp_path):
    p = tmp_path / "Modelfile"
    p.write_text(MF)
    assert MF.startswith("# Modelfile for Littlo-") and f"FROM ./{NEW}" in MF
    assert rename.modelfile_ok(AD, Q, _sha(OLD_MF), p, _mrec(MF)) is True


def test_modelfile_chain_fails_on_a_missing_link(tmp_path):
    p = tmp_path / "Modelfile"
    p.write_text(MF)
    assert rename.modelfile_ok(AD, Q, "u" * 64, p, _mrec(MF)) is False  # not S7's pin
    assert rename.modelfile_ok(AD, Q, _sha(OLD_MF), p, {"modelfile": {}}) is False  # no record entry
    assert (
        rename.modelfile_ok(AD, Q, _sha(OLD_MF), tmp_path / "missing", _mrec(MF)) is False
    )  # no shipped file
    r = _mrec(MF)
    r["modelfile"][AD][Q]["tested_text"] += " "  # tested text no longer the pinned bytes
    assert rename.modelfile_ok(AD, Q, _sha(OLD_MF), p, r) is False


@pytest.mark.parametrize(
    "old, new",
    [
        ("temperature 0", "temperature 0.1"),
        ("<|end|>", "<|eot|>"),
        (".Prompt", ".Messages"),
        ("Littlo notice", "Littlo notice, edited"),
        ("# Modelfile", "# modelfile"),
    ],
)
def test_modelfile_chain_fails_on_any_change_but_the_name(tmp_path, old, new):
    bad = MF.replace(old, new)
    p = tmp_path / "Modelfile"
    p.write_text(bad)
    assert rename.modelfile_ok(AD, Q, _sha(OLD_MF), p, _mrec(bad)) is False


def test_gguf_entry_fails_on_a_missing_link():
    with pytest.raises(ValueError):
        rename.gguf_entry(AD, Q, GATED, {"gguf": {}})


def test_retext_renames_text_and_hf_folders_but_not_frozen_records(tmp_path, monkeypatch):
    import subprocess

    (tmp_path / "release/fatura2/hf/Littlo-Invoice-FATURA2-9B-v1.0").mkdir(parents=True)
    (tmp_path / "release/fatura2/hf/Littlo-Invoice-FATURA2-9B-v1.0/README.md").write_text(
        "Littlo littlo LITTLO\n"
    )
    frozen = (
        tmp_path / "runs" / "manifests"
    )  # from parts: the export tool reads a joined path as a folder need
    frozen.mkdir(parents=True)
    (frozen / "x.json").write_text('{"repo": "Littlo"}\n')
    (tmp_path / "spec.py").write_text('FAMILY = "Littlo"\n')
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    monkeypatch.setattr(rename.spec, "CODE_ROOT", tmp_path)
    monkeypatch.setattr(rename, "RELEASE", tmp_path / "release/fatura2")
    rename.retext("Littlo", "Newname")
    assert (tmp_path / "spec.py").read_text() == 'FAMILY = "Newname"\n'
    new = tmp_path / "release/fatura2/hf/Newname-Invoice-FATURA2-9B-v1.0/README.md"
    assert new.read_text() == "Newname newname NEWNAME\n"
    assert (frozen / "x.json").read_text() == '{"repo": "Littlo"}\n'
    with pytest.raises(ValueError):
        rename.retext("Atomlet", "X")


# A broken record is a listed S8 problem (RecordError), never a traceback; the check still fails closed.
@pytest.mark.parametrize("field", ["ok", "data_sha256", "new", "identity_sha256"])
def test_a_missing_proof_field_is_a_record_error(field):
    r = copy.deepcopy(_rec())
    del r["gguf"][AD][Q][field]
    with pytest.raises(rename.RecordError):
        rename.gguf_entry(AD, Q, GATED, r)


def test_a_failed_proof_and_a_missing_link_are_record_errors():
    r = copy.deepcopy(_rec())
    r["gguf"][AD][Q]["ok"] = False
    with pytest.raises(rename.RecordError):
        rename.gguf_entry(AD, Q, GATED, r)
    with pytest.raises(rename.RecordError):
        rename.gguf_entry(AD, Q, GATED, {"gguf": {}})


@pytest.mark.parametrize(
    "content", [None, "{not json", '{"gguf": {}}', '{"gguf": {"a-v1-f": {"Q8_0": {"ok": true}}}}']
)
def test_s8_check_lists_a_broken_record_instead_of_raising(tmp_path, monkeypatch, capsys, content):
    from oi.e25 import hfcards

    bad = tmp_path / rename.RECORD.name
    if content is not None:  # None: the record is missing
        bad.write_text(content, encoding="utf-8")
    monkeypatch.setattr(rename, "RECORD", bad)
    assert hfcards.main(["check"]) == 1
    out = capsys.readouterr().out
    assert rename.RECORD.name in out and "the S8 check stopped here" in out
