"""gguf.py — E25 S5: merged bf16 -> GGUF BF16 -> Q8_0 and Q4_K_M with the pinned llama.cpp (prereg build.gguf).

Steps (any failure stops; no other quant type or option is tried, prereg E25-ONCE):
  1. convert_hf_to_gguf.py <merged> --outtype bf16 (the merged weights are bf16, so this step rounds nothing) with
     --model-name set to the release name, so general.name inside the shipped bytes is already the public one
     and a later rename of the FILE does not change its sha256;
  2. llama-quantize BF16 -> Q8_0 and BF16 -> Q4_K_M (each from the BF16 file, not chained);
  3. gguf.json (schema e25_gguf_v1): llama.cpp tag/commit and the binaries' own --version line, the converter venv's
     package versions, each file's bytes, sha256 and bytes per parameter, and the GGUF metadata that serving depends on
     (architecture, block count, nextn layers, BOS/EOS IDs, add_bos, chat template sha256), read back with gguf-py.
The BF16 GGUF is an intermediate (prereg reported_not_gated: an optional engine control); it is kept on S3, not shipped.
Usage (host): python -m oi.e25.gguf <adapter key> --merged <dir> --llama <llama.cpp source dir with build/bin>
              --conv-python <converter venv python> --out <dir> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from oi.e25 import spec

QUANTS = ("Q8_0", "Q4_K_M")
RELEASE_NAME = {a: r.split("/", 1)[1] for a, r in ((k, v.release_repo) for k, v in spec.ADAPTERS.items())}

META_SCRIPT = r"""
import json, sys, hashlib
import gguf
r = gguf.GGUFReader(sys.argv[1])
def val(n):
    f = r.fields.get(n)
    if f is None:
        return None
    p = f.parts[f.data[0]]
    if f.types and f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(p).decode("utf-8")
    v = p.tolist()
    return v[0] if isinstance(v, list) and len(v) == 1 else v
arch = val("general.architecture")
tmpl = val("tokenizer.chat_template")
n_params = sum(int(t.n_elements) for t in r.tensors)
print(json.dumps({
    "architecture": arch, "name": val("general.name"), "file_type": val("general.file_type"),
    "block_count": val(f"{arch}.block_count"), "nextn_predict_layers": val(f"{arch}.nextn_predict_layers"),
    "context_length": val(f"{arch}.context_length"),
    "bos_token_id": val("tokenizer.ggml.bos_token_id"), "eos_token_id": val("tokenizer.ggml.eos_token_id"),
    "eot_token_id": val("tokenizer.ggml.eot_token_id"), "add_bos_token": val("tokenizer.ggml.add_bos_token"),
    "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl else None,
    "n_tensors": len(r.tensors), "n_params": n_params,
}))
"""


def run(cmd: list[str], log: Path) -> str:
    with open(log, "a") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}), see {log}: {' '.join(cmd)}")
    return log.read_text()


def version_line(binary: Path) -> str:
    p = subprocess.run([str(binary), "--version"], capture_output=True, text=True)
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.startswith("version")]
    return lines[0] if lines else "unknown"


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs llama.cpp + a merged model
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", choices=sorted(spec.ADAPTERS))
    ap.add_argument("--merged", required=True, type=Path)
    ap.add_argument("--llama", required=True, type=Path)
    ap.add_argument("--conv-python", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from oi.eval.manifest import git_sha

    if a.out.exists() and any(a.out.glob("*.gguf")):
        raise SystemExit(f"{a.out} already holds GGUF files; never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    log = a.out / "gguf.log"
    name = RELEASE_NAME[a.adapter]
    bf16 = a.out / f"{name}-BF16.gguf"
    run(
        [
            str(a.conv_python),
            str(a.llama / "convert_hf_to_gguf.py"),
            str(a.merged),
            "--outtype",
            "bf16",
            "--outfile",
            str(bf16),
            "--model-name",
            name,
        ],
        log,
    )
    files = {"BF16": bf16}
    quantize = a.llama / "build" / "bin" / "llama-quantize"
    for q in QUANTS:
        files[q] = a.out / f"{name}-{q}.gguf"
        run([str(quantize), str(bf16), str(files[q]), q], log)
    pkgs = subprocess.run(
        [
            str(a.conv_python),
            "-c",
            "import importlib.metadata as m,json;print(json.dumps({p:m.version(p) "
            "for p in ('torch','transformers','numpy','sentencepiece','protobuf','gguf')}))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    out = {}
    for q, f in files.items():
        meta = json.loads(
            subprocess.run(
                [str(a.conv_python), "-c", META_SCRIPT, str(f)], capture_output=True, text=True, check=True
            ).stdout
        )
        size = f.stat().st_size
        out[q] = {
            "file": f.name,
            "bytes": size,
            "sha256": spec.sha256_file(f),
            "bytes_per_param": size / meta["n_params"],
            "meta": meta,
        }
    rec = {
        "schema": "e25_gguf_v1",
        "adapter": a.adapter,
        "dry_run": a.dry_run,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "ended": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "merged_dir": a.merged.name,
        "llama_cpp": {**spec.LLAMA_CPP, "quantize_version": version_line(quantize)},
        "converter_packages": json.loads(pkgs),
        "files": out,
    }
    (a.out / "gguf.json").write_text(json.dumps(rec, indent=2))
    print(
        json.dumps(
            {q: {k: v for k, v in d.items() if k != "meta"} | {"meta": d["meta"]} for q, d in out.items()},
            indent=1,
        )
    )
    print("GGUF_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
