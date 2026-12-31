"""spec.py — E25 release build: the fixed facts every E25 script reads.

Why one module: prereg/E25-fatura2-release-build.yaml holds the gates and the reference dev F1s; this module READS them
from that file (no second copy of a tolerance or a reference number can drift), and adds the build facts the prereg names
but does not list:
  - the three adapters: base key (oi.e22.bases), the adapter's storage prefix RELATIVE to the bucket (the bucket name
    comes from $OI_BUCKET at run time and is never written into the package), and where its pinned hashes live;
  - the llama.cpp pin (fixed at S0 with the other release build tools, before first use);
  - artefact keys, kinds and quant types, and the gate that decides each;
  - the E25-PRE sample: the first 3 dev docs of each of the 7 dev templates, in split-file order (21 docs);
  - the record formats (run IDs, gate-file paths), which the demo's release check reads.
Dev only (test-split rule): nothing here names, reads or selects a test document.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]

# The public family name. The ONE place it is set in code: release repos, GGUF names, Ollama names and
# the code-repo URL all derive from it. Static release text is renamed with `python -m oi.e25.rename retext`.
FAMILY = "Littlo"
ORG = "littleatomlabs"
CODE_REPO_URL = f"https://github.com/{ORG}/{FAMILY.lower()}"
PREREG = CODE_ROOT / "prereg" / "E25-fatura2-release-build.yaml"
EXPERIMENT_DIR_REL = "experiments/E25-fatura2-release-build"  # relative to the project root (outside git)

# llama.cpp release pinned in S0, before first use: the tag, its commit and the build number the release CI gave that commit.
LLAMA_CPP = {"tag": "v1.2.0", "commit": "7b923e60af99239b876f33c192b736623ab573cf", "build": "b13368"}

# Generation limits (prereg build.serving; E19 recipe): context 4,096, at most 1,024 new tokens, greedy.
N_CTX = 4096
N_PREDICT = 1024


@dataclass(frozen=True)
class Adapter:
    key: str  # prereg references key and the artefact-key prefix
    base_key: str  # oi.e22.bases.BASES key
    run: str  # the training run that made the adapter
    seed: int
    storage_rel: str  # prefix under s3://$OI_BUCKET/ (bucket never written here)
    hashes_from: str  # code-relative file that pins the adapter's sha256s
    release_repo: str  # the public name (nothing is created or uploaded in E25)


ADAPTERS: dict[str, Adapter] = {
    "a-v1-f": Adapter(
        "a-v1-f",
        "a",
        "e19-a-g1-s44",
        44,
        "train/e19-a-g1-s44/adapter/",  # prereg/E19-g1-test-selection.yaml adapter.s3 (the manifest's label is wrong there)
        "prereg/E19-g1-test-selection.yaml",
        f"{ORG}/{FAMILY}-Invoice-FATURA2-9B-v1.0",
    ),
    "granite-stack-d": Adapter(
        "granite-stack-d",
        "granite",
        "e21-granite-stack-s44",
        44,
        "loop/e21-granite-stack-s44/adapter/",
        "release/fatura2/CHECKSUMS-granite-stack-s44.txt",
        f"{ORG}/{FAMILY}-Invoice-FATURA2-8B-v1.0",
    ),
    "e22-phi4-stack-d": Adapter(
        "e22-phi4-stack-d",
        "phi4",
        "e22-phi4-stack-s43",
        43,
        "loop/e22-phi4-stack-s43/adapter/",
        "release/fatura2/CHECKSUMS-phi4-stack-s43.txt",
        f"{ORG}/{FAMILY}-Invoice-FATURA2-14B-v1.0",
    ),
}

# artefact suffix -> (kind, quant, gate id)
ARTEFACTS: dict[str, tuple[str, str, str]] = {
    "merged-bf16": ("merged", "bf16", "E25-M"),
    "gguf-q8_0": ("gguf", "Q8_0", "E25-Q8"),
    "gguf-q4_k_m": ("gguf", "Q4_K_M", "E25-Q4"),
}

# The adapter files a merge reads. Everything else in a stored adapter folder (stub README, tokenizer copies, chat template
# copy, train_summary) is NOT used: the tokenizer and chat template come from the base snapshot, unchanged (prereg build.merge).
MERGE_INPUTS = ("adapter_config.json", "adapter_model.safetensors")


def model_key(adapter: str, artefact: str) -> str:
    """The prereg model key, e.g. 'a-v1-f-gguf-q8_0'. Refuses any key the prereg does not list."""
    if adapter not in ADAPTERS or artefact not in ARTEFACTS:
        raise KeyError(f"unknown adapter/artefact {adapter!r}/{artefact!r}")
    key = f"{adapter}-{artefact}"
    if key not in prereg()["models"]:
        raise KeyError(f"{key} is not a model of {PREREG.name}")
    return key


def split_model_key(key: str) -> tuple[str, str]:
    for a in ADAPTERS:
        for s in ARTEFACTS:
            if key == f"{a}-{s}":
                return a, s
    raise KeyError(key)


def prereg() -> dict:
    import yaml

    return yaml.safe_load(PREREG.read_text(encoding="utf-8"))


def tolerance(gate: str) -> float:
    """The |ΔF1| bound of a gate, read from the prereg rule text (the first '<= x' in it), never typed here twice."""
    for g in prereg()["gates"]:
        if g["id"] == gate:
            m = re.search(r"<=\s*(0\.\d+)", g["rule"])
            if not m:
                raise ValueError(f"no '<= x' bound in the rule of {gate}")
            return float(m.group(1))
    raise KeyError(gate)


def reference(adapter: str) -> dict:
    """{'manifest': code-relative path, 'dev_f1': float} from the prereg references block."""
    return dict(prereg()["references"][adapter])


def rule_ref(gate: str) -> str:
    return f"prereg/{PREREG.name}#gates.{gate}"


# --- adapter hashes --------------------------------------------------------------------------------------------------
_SHA_LINE = re.compile(r"^([0-9a-f]{64})\s+\*?(\S+)\s*$")


def expected_hashes(adapter: str, code_root: Path | None = None) -> dict[str, str]:
    """{file name: sha256} pinned for the adapter. CHECKSUMS files are sha256sum format; A-v1-f's two hashes are the
    `adapter.sha256` block of prereg/E19-g1-test-selection.yaml (the bytes of its one test pass)."""
    a = ADAPTERS[adapter]
    p = (code_root or CODE_ROOT) / a.hashes_from
    if p.suffix == ".yaml":
        import yaml

        sha = yaml.safe_load(p.read_text(encoding="utf-8"))["adapter"]["sha256"]
        return {str(k): str(v) for k, v in sha.items()}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = _SHA_LINE.match(line)
        if m:
            out[m.group(2)] = m.group(1)
    return out


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def verify_adapter(adapter: str, folder: Path, hashes: dict[str, str] | None = None) -> list[str]:
    """Problems (empty = OK): every merge input must be pinned and match; any other pinned file present must match too."""
    want = hashes if hashes is not None else expected_hashes(adapter)
    bad = []
    for name in MERGE_INPUTS:
        if name not in want:
            bad.append(f"{name}: no pinned sha256 for {adapter}")
        elif not (folder / name).is_file():
            bad.append(f"{name}: missing in {folder}")
    for name, sha in sorted(want.items()):
        f = folder / name
        if f.is_file():
            got = sha256_file(f)
            if got != sha:
                bad.append(f"{name}: sha256 {got} != pinned {sha}")
    return bad


# --- E25-PRE sample --------------------------------------------------------------------------------------------------
def precheck_ids(split_file: Path | None = None) -> list[str]:
    """The first 3 dev docs of each dev template in split-file order (prereg E25-PRE): 21 doc IDs."""
    import json

    p = split_file or (CODE_ROOT / "oi" / "data" / "splits" / "fatura_official_v1.json")
    dev = json.loads(p.read_text(encoding="utf-8"))["dev"]
    seen: dict[str, list[str]] = {}
    for doc_id in dev:
        t = doc_id.split("_Instance")[0]
        seen.setdefault(t, [])
        if len(seen[t]) < 3:
            seen[t].append(doc_id)
    ids = [d for t in seen for d in seen[t]]
    if len(seen) != 7 or len(ids) != 21:
        raise ValueError(f"pre-check sample: {len(seen)} templates / {len(ids)} docs, want 7 / 21")
    return ids


# --- record formats (README "Record formats") ------------------------------------------------------------------------
def run_slug(key: str) -> str:
    """Run-ID slug: E25-train-<model key>-dev-<YYYYMMDD>-<hhmm> (made with oi.eval.manifest.make_run_id)."""
    return f"{key}-dev"


def gate_file_rel(gate: str, adapter: str) -> str:
    """Project-relative path of a gate_verdict_v1 file, e.g. .../gates/gate-E25-Q8-a-v1-f.json."""
    return f"{EXPERIMENT_DIR_REL}/gates/gate-{gate}-{adapter}.json"
