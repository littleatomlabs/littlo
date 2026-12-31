"""ggufname.py — family rename: rewrite only `general.name` in a GGUF and prove every tensor byte is unchanged.

Why this exists: the reviewed GGUF files carry the working name (Atomlet) in `general.name`. The lead renamed the
family to Littlo after the release gates ran. Re-quantising or re-scoring would change nothing that was
measured, so the files are rewritten in the metadata only:
- the header and every key/value pair are copied, except `general.name`, which gets the new value;
- every tensor-info record (name, dims, type, offset) is copied byte for byte;
- the tensor data section is streamed byte for byte from the old file; only the padding before it may change length.
`rewrite` returns a proof: the KV keys and values compared old vs new (only `general.name` may differ), the tensor-info
block sha256 (equal), the data-section sha256 (equal) and both files' sha256 and sizes. `verify` recomputes the same
proof from the two files on disk, so a reviewer can rerun it.

Standard library only (the gguf package is not installed and is not downloaded for this). GGUF v2/v3 layout,
little-endian, as written by llama.cpp: magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, KV pairs, tensor infos,
padding to `general.alignment` (default 32), data.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
from pathlib import Path

ALIGN_DEFAULT = 32
CHUNK = 1 << 24
# GGUF value types -> struct format for fixed-size scalars
_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
T_STRING, T_ARRAY = 8, 9


class GGUFError(ValueError):
    pass


def _read(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise GGUFError("unexpected end of file")
    return b


def _string(f) -> bytes:
    (n,) = struct.unpack("<Q", _read(f, 8))
    return _read(f, n)


def _value(f, t: int):
    """Returns (python value, raw bytes as stored)."""
    if t in _SCALAR:
        fmt = _SCALAR[t]
        raw = _read(f, struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0], raw
    if t == T_STRING:
        s = _string(f)
        return s.decode("utf-8"), struct.pack("<Q", len(s)) + s
    if t == T_ARRAY:
        head = _read(f, 12)
        et, n = struct.unpack("<IQ", head)
        parts, vals = [head], []
        for _ in range(n):
            v, raw = _value(f, et)
            vals.append(v)
            parts.append(raw)
        return vals, b"".join(parts)
    raise GGUFError(f"unknown GGUF value type {t}")


def parse_header(f) -> dict:
    """Reads magic..tensor infos. Returns the parts needed to rewrite and to prove the rewrite."""
    if _read(f, 4) != b"GGUF":
        raise GGUFError("not a GGUF file")
    (version,) = struct.unpack("<I", _read(f, 4))
    if version not in (2, 3):
        raise GGUFError(f"GGUF version {version} not handled")
    n_tensors, n_kv = struct.unpack("<QQ", _read(f, 16))
    kvs = []  # (key, type, value, raw bytes of the whole pair)
    for _ in range(n_kv):
        k = _string(f)
        (t,) = struct.unpack("<I", _read(f, 4))
        v, raw = _value(f, t)
        kvs.append((k.decode("utf-8"), t, v, struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + raw))
    ti_start = f.tell()
    tensors = []  # (name, shape, ggml type, offset) in file order
    for _ in range(n_tensors):
        name = _string(f).decode("utf-8")
        (nd,) = struct.unpack("<I", _read(f, 4))
        dims = list(struct.unpack(f"<{nd}Q", _read(f, 8 * nd)))
        t, off = struct.unpack("<IQ", _read(f, 12))
        tensors.append([name, dims, t, off])
    ti_end = f.tell()
    align = next((v for k, t, v, _ in kvs if k == "general.alignment"), ALIGN_DEFAULT)
    data_start = ti_end + (-ti_end % align)
    return {
        "version": version,
        "n_tensors": n_tensors,
        "kvs": kvs,
        "tensors": tensors,
        "ti_start": ti_start,
        "ti_end": ti_end,
        "align": align,
        "data_start": data_start,
    }


def _kv_bytes(key: str, value: str) -> bytes:
    k, v = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", T_STRING) + struct.pack("<Q", len(v)) + v


def _header(f, h: dict, name: str) -> bytes:
    """Magic..padding of a file with general.name := name and everything else as in `h` (read from `f`)."""
    f.seek(h["ti_start"])
    ti = _read(f, h["ti_end"] - h["ti_start"])
    f.seek(0)
    buf = io.BytesIO()
    buf.write(_read(f, 24))  # magic, version, n_tensors, n_kv: unchanged
    for k, _t, _v, raw in h["kvs"]:
        buf.write(_kv_bytes(k, name) if k == "general.name" else raw)
    buf.write(ti)
    buf.write(b"\x00" * (-buf.tell() % h["align"]))
    return buf.getvalue()


def identity_sha256(old: Path) -> str:
    """sha256 of what this writer would produce with general.name unchanged, computed without writing a file. Equal
    to the old file's sha256 iff the writer reproduces the reviewed bytes exactly when nothing changes."""
    with old.open("rb") as f:
        h = parse_header(f)
        name = next(v for k, _t, v, _ in h["kvs"] if k == "general.name")
        d = hashlib.sha256(_header(f, h, name))
        f.seek(h["data_start"])
        while b := f.read(CHUNK):
            d.update(b)
    return d.hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def _proof(old: Path, new: Path) -> dict:
    """Compares two GGUF files: KV pairs, tensor-info block and data section."""
    out: dict = {}
    hs = []
    for p in (old, new):
        with p.open("rb") as f:
            h = parse_header(f)
            f.seek(h["ti_start"])
            ti = _read(f, h["ti_end"] - h["ti_start"])
            f.seek(h["data_start"])
            d = hashlib.sha256()
            n = 0
            while b := f.read(CHUNK):
                d.update(b)
                n += len(b)
        hs.append((h, hashlib.sha256(ti).hexdigest(), d.hexdigest(), n))
    tensors_equal = hs[0][0]["tensors"] == hs[1][0]["tensors"]
    (ho, ti_o, d_o, n_o), (hn, ti_n, d_n, n_n) = hs
    ko = {k: (t, v) for k, t, v, _ in ho["kvs"]}
    kn = {k: (t, v) for k, t, v, _ in hn["kvs"]}
    changed = {
        k: [ko.get(k, (None, None))[1], kn.get(k, (None, None))[1]]
        for k in sorted(set(ko) | set(kn))
        if ko.get(k) != kn.get(k)
    }
    out.update(
        {
            "old": {"file": old.name, "bytes": old.stat().st_size, "sha256": _sha_file(old)},
            "new": {"file": new.name, "bytes": new.stat().st_size, "sha256": _sha_file(new)},
            "version": [ho["version"], hn["version"]],
            "kv_order_equal": [k for k, *_ in ho["kvs"]] == [k for k, *_ in hn["kvs"]],
            "kv_changed": changed,
            "n_tensors": [ho["n_tensors"], hn["n_tensors"]],
            "tensor_list_equal": tensors_equal,
            "tensor_list_sha256": [
                hashlib.sha256(json.dumps(h["tensors"]).encode()).hexdigest() for h in (ho, hn)
            ],
            "tensor_info_sha256": [ti_o, ti_n],
            "data_bytes": [n_o, n_n],
            "data_sha256": [d_o, d_n],
        }
    )
    out["ok"] = (
        ho["version"] == hn["version"]
        and out["kv_order_equal"]
        and set(changed) == {"general.name"}
        and ho["n_tensors"] == hn["n_tensors"]
        and tensors_equal
        and ti_o == ti_n
        and n_o == n_n
        and d_o == d_n
    )
    return out


def verify(old: Path, new: Path, new_name: str) -> dict:
    """The proof, plus: the new general.name is exactly `new_name`."""
    p = _proof(old, new)
    p["identity_sha256"] = identity_sha256(old)  # the writer, name unchanged, reproduces the old bytes
    p["ok"] = (
        p["ok"]
        and p["kv_changed"].get("general.name", [None, None])[1] == new_name
        and p["identity_sha256"] == p["old"]["sha256"]
    )
    return p


def rewrite(old: Path, new: Path, new_name: str) -> dict:
    """Writes `new` = `old` with general.name := new_name; refuses to overwrite. Returns verify(old, new, new_name)."""
    if new.exists():
        raise FileExistsError(f"{new} exists; the rename never overwrites")
    if old.resolve() == new.resolve():
        raise GGUFError("old and new are the same file")
    with old.open("rb") as f:
        h = parse_header(f)
        if sum(1 for k, *_ in h["kvs"] if k == "general.name") != 1:
            raise GGUFError("expected exactly one general.name")
        if next(t for k, t, *_ in h["kvs"] if k == "general.name") != T_STRING:
            raise GGUFError("general.name is not a string")
        head = _header(f, h, new_name)
        tmp = new.with_name(new.name + ".part")
        with tmp.open("xb") as g:
            g.write(head)
            f.seek(h["data_start"])
            while b := f.read(CHUNK):
                g.write(b)
    tmp.rename(new)
    return verify(old, new, new_name)


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if len(a) != 4 or a[0] not in ("rewrite", "verify"):
        print("usage: python -m oi.e25.ggufname {rewrite|verify} OLD.gguf NEW.gguf NEW_NAME", file=sys.stderr)
        return 2
    fn = rewrite if a[0] == "rewrite" else verify
    p = fn(Path(a[1]), Path(a[2]), a[3])
    print(json.dumps(p, indent=1))
    return 0 if p["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
