"""test_e25_ggufname.py — oi/e25/ggufname.py on small synthetic GGUF files (the family rename, metadata only).

Why synthetic: the real files are 5-16 GB and stay outside git; the layout rules (KV pairs, tensor infos, alignment
padding, data) are the same, so a hand-built file with arrays, scalars and two tensors exercises every branch.
"""

import struct

import pytest

from oi.e25 import ggufname as g


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _s(k.encode()) + struct.pack("<I", 8) + _s(v.encode())


def _make(path, name: str, align: int = 32, data: bytes = bytes(range(256)) * 3) -> None:
    kvs = [
        _kv_str("general.architecture", "llama"),
        _kv_str("general.name", name),
        _s(b"general.alignment") + struct.pack("<II", 4, align),
        _s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + _s(b"<a>") + _s(b"<b>"),
        _s(b"x.f") + struct.pack("<If", 6, 1.5),
    ]
    tis = [
        _s(b"t0") + struct.pack("<I", 2) + struct.pack("<QQ", 4, 8) + struct.pack("<IQ", 0, 0),
        _s(b"t1") + struct.pack("<I", 1) + struct.pack("<Q", 16) + struct.pack("<IQ", 0, 128),
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tis), len(kvs)) + b"".join(kvs) + b"".join(tis)
    head += b"\x00" * (-len(head) % align)
    path.write_bytes(head + data)


@pytest.mark.parametrize("new_name", ["Littlo-Invoice-FATURA2-9B-v1.0", "E", "Littlo-" + "x" * 300])
@pytest.mark.parametrize("align", [32, 64])
def test_rewrite_changes_only_general_name(tmp_path, new_name, align):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "Atomlet-Invoice-FATURA2-9B-v1.0", align)
    p = g.rewrite(old, new, new_name)
    assert p["ok"] is True
    assert p["kv_changed"] == {"general.name": ["Atomlet-Invoice-FATURA2-9B-v1.0", new_name]}
    assert (
        p["data_sha256"][0] == p["data_sha256"][1]
        and p["tensor_info_sha256"][0] == p["tensor_info_sha256"][1]
    )
    with new.open("rb") as f:
        h = g.parse_header(f)
    assert h["data_start"] % align == 0
    assert new.read_bytes()[h["data_start"] :] == old.read_bytes()[-768:]
    assert g.verify(old, new, new_name)["ok"] is True
    assert g.verify(old, new, "other")["ok"] is False


def test_refuses_overwrite_and_same_file(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "A")
    _make(new, "B")
    with pytest.raises(FileExistsError):
        g.rewrite(old, new, "C")
    with pytest.raises((g.GGUFError, FileExistsError)):
        g.rewrite(old, old, "C")


def test_verify_catches_a_changed_tensor_byte(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "A")
    g.rewrite(old, new, "B")
    b = bytearray(new.read_bytes())
    b[-1] ^= 1
    new.write_bytes(bytes(b))
    p = g.verify(old, new, "B")
    assert p["ok"] is False and p["data_sha256"][0] != p["data_sha256"][1]


def test_verify_catches_another_kv_change(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "A")
    _make(new, "B")  # same layout, but rebuild with a different float too
    b = new.read_bytes().replace(struct.pack("<f", 1.5), struct.pack("<f", 2.5))
    new.write_bytes(b)
    p = g.verify(old, new, "B")
    assert p["ok"] is False and set(p["kv_changed"]) == {"general.name", "x.f"}


def test_not_gguf(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(g.GGUFError):
        with p.open("rb") as f:
            g.parse_header(f)


def test_writer_reproduces_the_old_file_when_nothing_changes(tmp_path):
    old, same = tmp_path / "old.gguf", tmp_path / "same.gguf"
    _make(old, "Atomlet-Invoice-FATURA2-9B-v1.0")
    assert g.identity_sha256(old) == g._sha_file(old)
    g.rewrite(old, same, "Atomlet-Invoice-FATURA2-9B-v1.0")
    assert same.read_bytes() == old.read_bytes()


def test_tensor_list_parsed_and_compared(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "A")
    with old.open("rb") as f:
        assert g.parse_header(f)["tensors"] == [["t0", [4, 8], 0, 0], ["t1", [16], 0, 128]]
    p = g.rewrite(old, new, "B")
    assert p["tensor_list_equal"] is True and p["tensor_list_sha256"][0] == p["tensor_list_sha256"][1]


def test_verify_catches_a_changed_tensor_shape(tmp_path):
    old, new = tmp_path / "old.gguf", tmp_path / "new.gguf"
    _make(old, "A")
    g.rewrite(old, new, "B")
    b = new.read_bytes().replace(struct.pack("<QQ", 4, 8), struct.pack("<QQ", 8, 4), 1)
    new.write_bytes(b)
    p = g.verify(old, new, "B")
    assert p["ok"] is False and p["tensor_list_equal"] is False
