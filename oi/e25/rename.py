"""rename.py — the family name changes from the working name Atomlet to spec.FAMILY (Littlo), after the
release gates and the S7 Ollama checks had run.

Why a record and not new runs: the gated manifests and the S7 Ollama manifests are frozen evidence and keep the old
names (runs/manifests/ is never edited). What ships differs from what they measured in names only:
- each GGUF differs in the `general.name` value alone; every tensor byte is equal (oi.e25.ggufname proves it);
- each Modelfile is the tested one with only the name replaced (comments, FROM path and the NOTICE text it embeds);
  the record keeps the tested text, so the chain S7 pin -> tested text -> shipped file is checked without git.
`release/fatura2/RENAME-FAMILY.json` (written by `build`) holds that proof per file. The cards and the S8 check use it to
map the tested file to the shipped one; they refuse a record that is missing, fails its own proof, or points at a
file that is not the one on disk.

`build` reads the tested Modelfiles from git at the commit S7 tested them (`TESTED_REV`, the reviewed release commit),
checks them against the S7 manifests' modelfile_sha256, and takes the GGUF proofs written by `ggufname rewrite`.
The public code repository has neither that commit nor the GGUF files, so there the record can be checked (the cards,
the S8 check and the tests read it) but not rebuilt; `build` runs only in the private build tree.
A record that is missing, unreadable or fails its proof raises RecordError, which the S8 check lists as a problem.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from oi.e25 import ollama, spec

OLD_FAMILY, NEW_FAMILY = "Atomlet", spec.FAMILY  # the working name, and the name set in spec
TESTED_REV = "b8df3bdff61b5874942de646db789bfbb0e936ce"  # the reviewed release commit before the rename
RELEASE = spec.CODE_ROOT / "release" / "fatura2"
RECORD = RELEASE / "RENAME-FAMILY.json"  # name-independent, so a second rename keeps the path
MANIFESTS = spec.CODE_ROOT / "runs" / "manifests"


def old_name(new: str) -> str:
    """The working-name form of a release, GGUF or Ollama name (Littlo-… -> Atomlet-…, littlo-… -> atomlet-…)."""
    return new.replace(NEW_FAMILY, OLD_FAMILY).replace(NEW_FAMILY.lower(), OLD_FAMILY.lower())


def new_text(old: str) -> str:
    """The working name replaced by the family name; the only change a shipped Modelfile may have."""
    return old.replace(OLD_FAMILY, NEW_FAMILY).replace(OLD_FAMILY.lower(), NEW_FAMILY.lower())


def old_ollama_name(adapter: str, quant: str) -> str:
    """The Ollama name the S7 manifests recorded."""
    return old_name(ollama.ollama_name(adapter, quant))


def directives(text: str) -> str:
    """The Modelfile lines that decide the prompt and decoding: the TEMPLATE block and every PARAMETER line."""
    t = re.search(r'^TEMPLATE """.*?"""$', text, re.M | re.S)
    if t is None:
        raise ValueError("Modelfile has no TEMPLATE block")
    return "\n".join([t[0], *re.findall(r"^PARAMETER .*$", text, re.M)])


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class RecordError(ValueError):
    """The rename record is missing, unreadable, or does not prove a names-only change."""


def load() -> dict:
    try:
        return json.loads(RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError) as x:
        raise RecordError(f"{RECORD.name}: cannot be read ({type(x).__name__})") from x


def gguf_entry(adapter: str, quant: str, gated: dict, rec: dict | None = None) -> dict:
    """The shipped GGUF for the gated artefact `gated` (file, bytes, sha256 from its manifest). Refuses a record whose
    proof fails, whose old side is not the gated file, or whose new name is not this repo's."""
    try:
        e = (rec or load())["gguf"][adapter][quant]
    except (KeyError, TypeError) as x:
        raise RecordError(f"{RECORD.name}: no rename link for {adapter} {quant}") from x
    want_new = ollama.gguf_name(adapter, quant)
    try:
        ok = _proven(e, gated, quant, want_new)
    except (KeyError, TypeError, IndexError) as x:  # a field missing or of the wrong shape is a failed proof
        raise RecordError(f"{RECORD.name}: {adapter} {quant} lacks the proof field {x}") from x
    if not ok:
        raise RecordError(
            f"{RECORD.name}: {adapter} {quant} is not a proven metadata-only rename of the gated GGUF"
        )
    return e["new"]


def _proven(e: dict, gated: dict, quant: str, want_new: str) -> bool:
    return (
        e["ok"] is True
        and set(e["kv_changed"]) == {"general.name"}
        and e["kv_changed"]["general.name"]
        == [old_name(want_new[: -len(f"-{quant}.gguf")]), want_new[: -len(f"-{quant}.gguf")]]
        and e.get("tensor_list_equal") is True
        and e["tensor_list_sha256"][0] == e["tensor_list_sha256"][1]
        and e["identity_sha256"] == e["old"]["sha256"]
        and e["tensor_info_sha256"][0] == e["tensor_info_sha256"][1]
        and e["data_sha256"][0] == e["data_sha256"][1]
        and e["data_bytes"][0] == e["data_bytes"][1]
        and (e["old"]["file"], e["old"]["bytes"], e["old"]["sha256"])
        == (gated["file"], gated["bytes"], gated["sha256"])
        and e["new"]["file"] == want_new
    )


def modelfile_ok(
    adapter: str, quant: str, tested_sha256: str, shipped: Path, rec: dict | None = None
) -> bool:
    """True iff the chain holds: S7's pinned sha (`tested_sha256`) -> the tested text kept in the record (its sha256 is
    that pin) -> the shipped file, which must equal the tested text with only the name changed. A missing link, or any
    other difference (template, parameters, licence text, a comment), is False."""
    try:
        e = (rec or load())["modelfile"][adapter][quant]
        tested = e["tested_text"]
    except (KeyError, FileNotFoundError, TypeError):
        return False
    return (
        tested_sha256 == e["tested_sha256"] == _sha(tested.encode("utf-8"))
        and shipped.is_file()
        and shipped.read_bytes() == new_text(tested).encode("utf-8")
        and e["shipped_sha256"] == _sha(shipped.read_bytes())
        and directives(tested) == directives(shipped.read_text(encoding="utf-8"))
    )


def _s7(adapter: str, quant: str) -> dict:
    hits = [
        m
        for p in sorted(MANIFESTS.glob(f"E25-train-s7-ollama-{adapter}-{quant.lower()}-*.json"))
        if "superseded_by" not in (m := json.loads(p.read_text(encoding="utf-8")))
    ]
    if len(hits) != 1:
        raise FileNotFoundError(f"{adapter} {quant}: expected 1 current S7 manifest, found {len(hits)}")
    return hits[0]


def build(proofs: Path) -> dict:
    """The record from the GGUF proofs (one JSON per file from `ggufname rewrite`, in `proofs/`) and the tested
    Modelfiles read from git at TESTED_REV."""
    rec: dict = {
        "what": f"{OLD_FAMILY} -> {NEW_FAMILY}. GGUF: general.name only, tensors byte-equal. Modelfile: the S7-tested text "
        "(kept below) with only the family name replaced.",
        "tested_rev": TESTED_REV,
        "gguf": {},
        "modelfile": {},
    }
    for adapter in spec.ADAPTERS:
        size = ollama.size_of(adapter)
        rec["gguf"][adapter], rec["modelfile"][adapter] = {}, {}
        for q in ollama.QUANTS:
            p = json.loads(
                (proofs / f"{ollama.gguf_name(adapter, q)}.proof.json").read_text(encoding="utf-8")
            )
            rec["gguf"][adapter][q] = p
            rel = f"release/fatura2/ollama/Modelfile-{size}-{q}"
            tested = subprocess.run(
                ["git", "-C", str(spec.CODE_ROOT), "show", f"{TESTED_REV}:{rel}"],
                capture_output=True,
                check=True,
            ).stdout
            s7 = _s7(adapter, q)["artefact"]
            if _sha(tested) != s7["modelfile_sha256"]:
                raise ValueError(f"{rel}@{TESTED_REV[:7]} is not the Modelfile S7 tested")
            shipped = (spec.CODE_ROOT / rel).read_bytes()
            if shipped != new_text(tested.decode("utf-8")).encode("utf-8"):
                raise ValueError(
                    f"{rel}: the shipped Modelfile differs from the tested one in more than the name"
                )
            rec["modelfile"][adapter][q] = {
                "path": rel,
                "tested_text": tested.decode("utf-8"),
                "tested_sha256": _sha(tested),
                "tested_directives_sha256": _sha(directives(tested.decode("utf-8")).encode()),
                "shipped_sha256": _sha(shipped),
                "shipped_directives_sha256": _sha(directives(shipped.decode("utf-8")).encode()),
            }
    return rec


# Never retexted: frozen evidence keeps the names it was written with; the demo is another stream's code
FROZEN = (
    "runs/manifests/",
    "prereg/",
    "release/fatura2/gates/",
    "ops/gcp/demo/",
    "ops/space/",
    "scripts/e24_",
    "tests/test_e24_",
)


def retext(old: str, new: str) -> list[str]:
    """Replaces family name `old` by `new` (Title, lower and UPPER case) in every tracked text file outside FROZEN,
    including the FAMILY setting in spec.py, and renames release/fatura2/hf/<old>-* folders. Returns the files changed.
    Run on a clean worktree; review the diff before committing."""
    if old == OLD_FAMILY:
        raise ValueError(f"{OLD_FAMILY} is the working name the frozen records keep; it is never retexted")
    root = spec.CODE_ROOT
    files = subprocess.run(
        ["git", "-C", str(root), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    changed = []
    for f in files:
        if f.startswith(FROZEN) or f == "oi/e25/rename.py":
            continue
        p = root / f
        try:
            t = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        u = t.replace(old, new).replace(old.lower(), new.lower()).replace(old.upper(), new.upper())
        if u != t:
            p.write_text(u, encoding="utf-8")
            changed.append(f)
    for d in sorted((RELEASE / "hf").glob(f"{old}-*")):
        subprocess.run(
            ["git", "-C", str(root), "mv", str(d), str(d.with_name(new + d.name[len(old) :]))], check=True
        )
        changed.append(str(d.relative_to(root)))
    return changed


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if len(a) == 3 and a[0] == "retext":
        ch = retext(a[1], a[2])
        print(f"{len(ch)} files or folders changed; now run the suite and review `git diff`")
        return 0
    if len(a) != 2 or a[0] != "build":
        print("usage: python -m oi.e25.rename build PROOFS_DIR | retext OLD NEW", file=sys.stderr)
        return 2
    rec = build(Path(a[1]))
    RECORD.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    bad = [
        f"{ad} {q}"
        for ad in rec["modelfile"]
        for q, e in rec["modelfile"][ad].items()
        if e["tested_directives_sha256"] != e["shipped_directives_sha256"] or not rec["gguf"][ad][q]["ok"]
    ]
    print(f"wrote {RECORD.relative_to(spec.CODE_ROOT)}; problems: {bad or 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
