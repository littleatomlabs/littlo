"""infer.py — E25 S4/S6 on a GPU host: the E25-PRE pre-checks and the ONE gated dev run of a merged or GGUF artefact.
Rules: prereg/E25-fatura2-release-build.yaml (E25-PRE, E25-ONCE, build.serving).

Prompts: oi.e21.prompts.stack_prompt (fatura_prompt_v1 in the base's chat template, thinking off), the exact call of the
reference runs (oi.train.infer_fatura, oi.e22.infer). The tokenizer is the artefact's (the base's files, copied unchanged
by merge.py). The HF token IDs of a prompt are tok(prompt, add_special_tokens=False): on all 1,400 dev prompts that gives
exactly the reference runs' prompt-token totals (322,881 / 288,943 / 260,530, the in_tokens of the three selecting dev
manifests; checked on the laptop 2026-12-16, both settings agree because none of the three tokenizers adds a special token).

Engines:
  vllm   merged bf16: vLLM offline batch, greedy, max_model_len 4,096, max_tokens 1,024 (the reference setup);
  llama  GGUF: the pinned llama.cpp llama-server, greedy (temperature 0), per-slot context 4,096 (-c 4096 x parallel
         slots), n_predict 1,024, prompt cache off; the server's slots, batch sizes and seed are recorded (prereg n15);
  hf     DRY-RUN ONLY: transformers greedy generate as a stand-in for vLLM on a laptop (no CUDA); never a gated run.

precheck  the fixed 21-doc sample (spec.precheck_ids). No F1. Checks:
            (a) GGUF only: llama-server /tokenize (add_special, parse_special: what /completion feeds the model) equals
                the HF IDs on 21/21;
            (b) no output stops at the generation limit;
            (c) the engine's stop IDs vs the expected set = the base generation_config's eos IDs + the chat template's
                end-of-turn token. Recorded both ways: `strict_equal` and `covers` (expected subset of engine), with the
                extra IDs listed. llama.cpp marks extra end-of-generation tokens by its own vocab rules (dry-run: Qwen3.5
                gets <|endoftext|> and three FIM tokens); which reading the prereg means is settled before
                the run, and this script blocks a gated run only when `covers` fails.
          Every attempt is its own folder precheck-<n> (never overwritten) plus a line in attempts.jsonl (append-only).
gated     all 1,400 dev docs, once (E25-ONCE): refuses if this artefact's gated folder already holds an infer.json, and
          unless its last pre-check passed (a) and (c) and either passed (b) or carries --b-no-config-fault "<why>"
          (prereg n16: the model itself loops on a sample doc; it goes to the gated run as it is).
Writes predictions.jsonl ({doc_id, raw}, the scorer's format), details.jsonl (per doc: prompt/output token counts, finish,
last token, and for the pre-check the prompt IDs that the G3 reference file needs) and infer.json (schema e25_infer_v1).
Usage (host, ~/oi/code): python -m oi.e25.infer {precheck|gated} <model key> --artefact <merged dir | .gguf>
     --tokenizer-dir <merged dir> --engine {vllm|llama} --usd-per-h X [--llama-bin <dir>] [--parallel 4]
     [--b-no-config-fault WHY] [--out-root runs/outputs/e25] [--dry-run [--limit N] [--engine hf]]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from oi.e25 import spec

SERVER = {"parallel": 4, "batch": 2048, "ubatch": 512, "seed": 0}


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["precheck", "gated"])
    ap.add_argument("model")
    ap.add_argument("--artefact", required=True, type=Path)
    ap.add_argument("--tokenizer-dir", required=True, type=Path)
    ap.add_argument("--engine", required=True, choices=["vllm", "llama", "hf"])
    ap.add_argument("--usd-per-h", type=float, default=0.0)
    ap.add_argument("--llama-bin", type=Path)
    ap.add_argument("--parallel", type=int, default=SERVER["parallel"])
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--b-no-config-fault", default="")
    ap.add_argument("--out-root", type=Path, default=Path("runs/outputs/e25"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    check_args(a)
    return a


def check_args(a: argparse.Namespace) -> None:
    """Refusals before any model or file is touched (unit-tested)."""
    _, art = spec.split_model_key(spec.model_key(*spec.split_model_key(a.model)))
    kind = spec.ARTEFACTS[art][0]
    if kind == "merged" and a.engine == "llama":
        raise SystemExit("a merged artefact is scored with vLLM (prereg build.serving.merged)")
    if kind == "gguf" and a.engine != "llama":
        raise SystemExit("a GGUF artefact is scored with llama-server (prereg build.serving.gguf)")
    if a.engine == "hf" and not a.dry_run:
        raise SystemExit("--engine hf is a laptop stand-in for vLLM: dry-run only")
    if a.limit and not a.dry_run:
        raise SystemExit("--limit is dry-run only: a pre-check is the fixed 21 docs, a gated run all 1,400")
    if a.b_no_config_fault and a.kind != "gated":
        raise SystemExit("--b-no-config-fault belongs to a gated run (prereg n16)")
    if a.engine == "llama" and not a.llama_bin:
        raise SystemExit("--llama-bin (the pinned build's bin dir) is required for llama-server")


# --- prompts, IDs, stop tokens ----------------------------------------------------------------------------------------
def end_token_id(tok) -> int:
    """The token the chat template puts right after an assistant turn's content (the end-of-turn token)."""
    marker = "XYZZYMARK"
    s = tok.apply_chat_template(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": marker}],
        tokenize=False,
        enable_thinking=False,
    )
    return tok(s[s.index(marker) + len(marker) :], add_special_tokens=False)["input_ids"][0]


def expected_stop_ids(tok, tokenizer_dir: Path) -> list[int]:
    """prereg E25-PRE (c): the base generation_config's eos IDs (none if the base has no generation_config.json) and the
    chat template's end-of-turn token."""
    ids = {end_token_id(tok)}
    gc = tokenizer_dir / "generation_config.json"
    if gc.is_file():
        e = json.loads(gc.read_text()).get("eos_token_id")
        ids |= set(e if isinstance(e, list) else [e] if e is not None else [])
    return sorted(ids)


def stop_check(engine_ids: list[int], expected: list[int]) -> dict:
    e, x = set(engine_ids), set(expected)
    return {
        "engine": sorted(e),
        "expected": sorted(x),
        "extra": sorted(e - x),
        "missing": sorted(x - e),
        "strict_equal": e == x,
        "covers": x <= e,
    }


def load_rows(kind: str, limit: int) -> tuple[list[dict], dict]:
    from oi.train.fatura_io import export_dir, read_export

    rows, info = read_export(export_dir(), "dev")
    if kind == "precheck":
        by = {r["doc_id"]: r for r in rows}
        rows = [by[i] for i in spec.precheck_ids()]
    if limit:
        rows = rows[:limit]
    return rows, info


def artefact_record(path: Path) -> dict:
    if path.is_file():
        return {"file": path.name, "bytes": path.stat().st_size, "sha256": spec.sha256_file(path)}
    files = sorted(p for p in path.iterdir() if p.is_file())
    idx = path / "model.safetensors.index.json"
    main = idx if idx.is_file() else path / "model.safetensors"
    return {
        "file": main.name,
        "bytes": main.stat().st_size,
        "sha256": spec.sha256_file(main),
        "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": spec.sha256_file(p)} for p in files],
    }


def same_artefact(pre: dict, now: dict) -> bool:
    """True when the pre-checked artefact is byte-identical to this one (every file, for a merged folder)."""
    if pre.get("sha256") != now.get("sha256"):
        return False
    key = lambda fs: sorted((f["name"], f["sha256"]) for f in fs or [])  # noqa: E731
    return key(pre.get("files")) == key(now.get("files"))


# --- engines ----------------------------------------------------------------------------------------------------------
def gen_vllm(
    art: Path, prompts: list[str], tok
) -> tuple[list[dict], list[int], dict]:  # pragma: no cover - GPU
    import vllm
    from vllm import SamplingParams

    from oi.infer.local import LocalConfig, load

    cfg = LocalConfig(model=str(art), max_model_len=spec.N_CTX, max_new_tokens=spec.N_PREDICT)
    llm = load(cfg)
    etok = llm.get_tokenizer()
    stop = {etok.eos_token_id}
    try:  # vLLM adds the generation config's eos IDs to the stop set (update_from_generation_config)
        g = llm.llm_engine.model_config.try_get_generation_config() or {}
        e = g.get("eos_token_id")
        stop |= set(e if isinstance(e, list) else [e] if e is not None else [])
    except Exception as ex:  # recorded, never silently assumed
        stop_note = f"generation config not read: {type(ex).__name__}"
    else:
        stop_note = "tokenizer eos + generation config eos"
    t0 = time.perf_counter()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=spec.N_PREDICT))
    wall = time.perf_counter() - t0
    res = []
    for o in outs:
        c = o.outputs[0]
        ids = list(c.token_ids)
        res.append(
            {
                "raw": c.text,
                "n_prompt": len(o.prompt_token_ids),
                "n_out": len(ids),
                "finish": "length" if c.finish_reason == "length" else "stop",
                "last_token": ids[-1] if ids else None,
                "stop_reason": c.stop_reason,
            }
        )
    return (
        res,
        sorted(stop),
        {
            "engine": "vllm",
            "vllm": vllm.__version__,
            "stop_ids_source": stop_note,
            "wall_s": wall,
            "max_model_len": spec.N_CTX,
            "max_tokens": spec.N_PREDICT,
            "temperature": 0.0,
        },
    )


def gen_hf(
    art: Path, prompts: list[str], tok, tokenizer_dir: Path
) -> tuple[list[dict], list[int], dict]:  # pragma: no cover
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(art), dtype=torch.bfloat16)
    stop = sorted({tok.eos_token_id} | set(expected_stop_ids(tok, tokenizer_dir)))  # mimics vLLM's set
    res, t0 = [], time.perf_counter()
    for p in prompts:
        ids = tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"]
        out = m.generate(
            ids, max_new_tokens=spec.N_PREDICT, do_sample=False, eos_token_id=stop, pad_token_id=stop[0]
        )
        new = out[0, ids.shape[1] :].tolist()
        stopped = bool(new) and new[-1] in stop
        body = new[:-1] if stopped else new
        res.append(
            {
                "raw": tok.decode(body, skip_special_tokens=True),
                "n_prompt": ids.shape[1],
                "n_out": len(new),
                "finish": "stop" if stopped else "length",
                "last_token": new[-1] if new else None,
            }
        )
    return (
        res,
        stop,
        {
            "engine": "hf-dryrun",
            "transformers": transformers.__version__,
            "wall_s": time.perf_counter() - t0,
            "max_tokens": spec.N_PREDICT,
            "temperature": 0.0,
        },
    )


class LlamaServer:  # pragma: no cover - needs the llama.cpp binary
    def __init__(self, bin_dir: Path, gguf: Path, parallel: int, port: int, log: Path, verbose: bool):
        self.argv = [
            str(bin_dir / "llama-server"),
            "-m",
            str(gguf),
            "-c",
            str(spec.N_CTX * parallel),
            "-np",
            str(parallel),
            "-b",
            str(SERVER["batch"]),
            "-ub",
            str(SERVER["ubatch"]),
            "--seed",
            str(SERVER["seed"]),
            "-ngl",
            "999",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if verbose:
            self.argv.append(
                "-v"
            )  # prints the EOG token list at load (pre-check (c)); per-request lines too, so pre-check only
        self.url, self.log = f"http://127.0.0.1:{port}", log
        self.version = subprocess.run(
            [str(bin_dir / "llama-server"), "--version"], capture_output=True, text=True
        )
        self.version = next(
            (
                ln
                for ln in (self.version.stdout + self.version.stderr).splitlines()
                if ln.startswith("version")
            ),
            "unknown",
        )

    def __enter__(self):
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen(self.argv, stdout=self.fh, stderr=subprocess.STDOUT)
        for _ in range(900):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited ({self.proc.returncode}); see {self.log}")
            try:
                if self.get("/health").get("status") == "ok":
                    return self
            except OSError:
                pass
            time.sleep(1)
        raise SystemExit("llama-server did not become healthy in 15 min")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.fh.close()

    def get(self, path: str) -> dict:
        import urllib.request

        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read())

    def post(self, path: str, body: dict, timeout: float = 1800) -> dict:
        import urllib.request

        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def eog_ids(self) -> list[int]:
        import re

        return sorted(
            {
                int(m.group(1))
                for m in re.finditer(
                    r"EOG token\s*=\s*(\d+)", self.log.read_text(encoding="utf-8", errors="replace")
                )
            }
        )


def gen_llama(
    srv: LlamaServer, prompts: list[str], parallel: int
) -> tuple[list[dict], dict]:  # pragma: no cover
    from concurrent.futures import ThreadPoolExecutor

    body = {
        "n_predict": spec.N_PREDICT,
        "temperature": 0.0,
        "seed": SERVER["seed"],
        "cache_prompt": False,
        "return_tokens": True,
        "stream": False,
    }

    def one(p: str) -> dict:
        r = srv.post("/completion", {**body, "prompt": p})
        toks = r.get("tokens") or []
        return {
            "raw": r["content"],
            "n_prompt": r.get("tokens_evaluated"),
            "n_out": r.get("tokens_predicted"),
            "finish": "length" if r.get("stop_type") == "limit" else "stop",
            "stop_type": r.get("stop_type"),
            "last_token": toks[-1] if toks else None,
            "truncated": r.get("truncated"),
        }

    t0 = time.perf_counter()
    with ThreadPoolExecutor(parallel) as ex:
        res = list(ex.map(one, prompts))
    return res, {"engine": "llama-server", "wall_s": time.perf_counter() - t0, "request": body}


# --- main ---------------------------------------------------------------------------------------------------------------
def next_attempt(d: Path) -> int:
    n = 1
    while (d / f"precheck-{n}").exists():
        n += 1
    return n


def last_precheck(d: Path) -> dict | None:
    n = next_attempt(d) - 1
    p = d / f"precheck-{n}" / "infer.json"
    return json.loads(p.read_text()) if n and p.is_file() else None


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU host or the dry-run setup
    a = parse(argv)
    from transformers import AutoTokenizer

    from oi.datalayer.infer_d import instance_type
    from oi.e21.prompts import stack_prompt
    from oi.e22.split import ids_sha256
    from oi.eval.manifest import git_sha

    adapter, art = spec.split_model_key(a.model)
    kind, quant, gate = spec.ARTEFACTS[art]
    mdir = a.out_root / a.model
    if a.kind == "precheck":
        n = next_attempt(mdir)
        out = mdir / f"precheck-{n}"
    else:
        out = mdir / "gated"
        if (out / "infer.json").exists():
            raise SystemExit(
                f"{out}/infer.json exists: one gated run per artefact (E25-ONCE); a second needs the lead"
            )
        pre = last_precheck(mdir)
        if pre is None:
            raise SystemExit("no pre-check for this artefact: run `precheck` first (E25-PRE)")
        c = pre["checks"]
        if (kind == "gguf" and not c["a"]["pass"]) or not c["c"]["covers"]:
            raise SystemExit(
                "the last pre-check failed (a) or (c): fix configuration and pre-check again (E25-PRE)"
            )
        if not c["b"]["pass"] and not a.b_no_config_fault:
            raise SystemExit(
                "the last pre-check failed (b): fix configuration, or pass --b-no-config-fault '<why>' (prereg n16)"
            )
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    rows, info = load_rows(a.kind, a.limit)
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer_dir), trust_remote_code=False)
    prompts = [stack_prompt(tok, r["text"]) for r in rows]
    hf_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    expected = expected_stop_ids(tok, a.tokenizer_dir)
    art_rec = artefact_record(a.artefact)
    if a.kind == "gated" and same_artefact(pre["artefact"], art_rec) is False:
        raise SystemExit(  # a re-convert after a failed pre-check must be pre-checked again
            "this artefact's sha256 differs from the one the last pre-check ran on: pre-check it again (E25-PRE)"
        )
    server, llama_cpp, tok_check = None, None, None
    if a.engine == "llama":
        log = out / "llama-server.log"
        srv = LlamaServer(a.llama_bin, a.artefact, a.parallel, a.port, log, verbose=(a.kind == "precheck"))
        with srv:
            srv_ids = [
                srv.post("/tokenize", {"content": p, "add_special": True, "parse_special": True})["tokens"]
                for p in prompts
            ]
            res, eng = gen_llama(srv, prompts, a.parallel)
            props = srv.get("/props")
        engine_stop = srv.eog_ids() if a.kind == "precheck" else last_precheck(mdir)["stop_ids"]["engine"]
        eq = [s == h for s, h in zip(srv_ids, hf_ids, strict=True)]
        tok_check = {
            "n": len(eq),
            "n_equal": sum(eq),
            "pass": all(eq),
            "mismatch_doc_ids": [r["doc_id"] for r, e in zip(rows, eq, strict=True) if not e],
            "n_evaluated_equal": sum(int(r["n_prompt"] == len(h)) for r, h in zip(res, hf_ids, strict=True)),
        }
        server = {
            **SERVER,
            "parallel": a.parallel,
            "ctx_total": spec.N_CTX * a.parallel,
            "ctx_per_slot": spec.N_CTX,
            "n_gpu_layers": 999,
            "argv_flags": srv.argv[3:],
            "props_eos": props.get("eos_token"),
            "props_bos": props.get("bos_token"),
            "total_slots": props.get("total_slots"),
        }
        llama_cpp = {**spec.LLAMA_CPP, "version_line": srv.version, "build_info": props.get("build_info")}
    elif a.engine == "vllm":
        res, engine_stop, eng = gen_vllm(a.artefact, prompts, tok)
    else:
        res, engine_stop, eng = gen_hf(a.artefact, prompts, tok, a.tokenizer_dir)
    hits = [r["doc_id"] for r, x in zip(rows, res, strict=True) if x["finish"] == "length"]
    sc = stop_check(engine_stop, expected)
    stopped_last = [x["last_token"] for x in res if x["finish"] == "stop"]
    checks = {
        "a": tok_check if kind == "gguf" else {"pass": True, "note": "GGUF only"},
        "b": {"pass": not hits, "limit_hits": hits},
        "c": {
            **sc,
            "pass": sc["covers"],
            "stops_on_expected": sum(int(t in sc["expected"]) for t in stopped_last),
            "stops_total": len(stopped_last),
            # llama.cpp may also stop on its own extra end-of-generation IDs; name every doc that did
            "extra_only_doc_ids": [
                r["doc_id"]
                for r, x in zip(rows, res, strict=True)
                if x["finish"] == "stop" and x["last_token"] not in sc["expected"]
            ],
        },
    }
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r, x in zip(rows, res, strict=True):
            fh.write(json.dumps({"doc_id": r["doc_id"], "raw": x["raw"]}, ensure_ascii=False) + "\n")
    with open(out / "details.jsonl", "w", encoding="utf-8") as fh:
        for r, x, h in zip(rows, res, hf_ids, strict=True):
            d = {"doc_id": r["doc_id"], **{k: v for k, v in x.items() if k != "raw"}}
            if a.kind == "precheck":
                d["prompt_ids"] = h
            fh.write(json.dumps(d) + "\n")
    gpu = "none"
    try:
        gpu = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
            )
            .stdout.strip()
            .splitlines()[0]
        )
    except (OSError, IndexError):
        pass
    rec = {
        "schema": "e25_infer_v1",
        "kind": a.kind,
        "attempt": n if a.kind == "precheck" else None,
        "model": a.model,
        "adapter": adapter,
        "gate": gate,
        "dry_run": a.dry_run,
        "started": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "split": "dev",
        "n_docs": len(rows),
        "limit": a.limit,
        "doc_ids_sha256": ids_sha256(sorted(r["doc_id"] for r in rows)),
        "export": {"split": "dev", "sha256": info["files"]["dev"], "fatura": info["fatura_content_sha256"]},
        "prompt": "fatura_prompt_v1 via oi.e21.prompts.stack_prompt",
        "artefact": {"kind": kind, "quant": quant, "path": a.artefact.name, **art_rec},
        "tokenizer_dir": a.tokenizer_dir.name,
        "engine": eng,
        "server": server,
        "llama_cpp": llama_cpp,
        "stop_ids": sc,
        "checks": checks,
        "b_no_config_fault": a.b_no_config_fault or None,
        "counts": {
            "limit_hits": len(hits),
            "prompt_tokens_hf": sum(len(h) for h in hf_ids),
            "out_tokens": sum(int(x["n_out"] or 0) for x in res),
        },
        "hardware": {"gpu": gpu, "usd_per_h": a.usd_per_h, "instance_type": instance_type()},
        "ended": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "infer.json").write_text(json.dumps(rec, indent=2))
    with open(mdir / "attempts.jsonl", "a") as fh:
        fh.write(
            json.dumps(
                {
                    "kind": a.kind,
                    "attempt": rec["attempt"],
                    "started": rec["started"],
                    "dir": out.name,
                    "checks": {k: v.get("pass") for k, v in checks.items()},
                    "git_sha": rec["git_sha"],
                }
            )
            + "\n"
        )
    print(
        json.dumps(
            {
                "model": a.model,
                "kind": a.kind,
                "dir": str(out),
                "checks": checks,
                "wall_s": eng.get("wall_s"),
            },
            indent=1,
            default=str,
        )
    )
    print("E25_INFER_DONE", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
