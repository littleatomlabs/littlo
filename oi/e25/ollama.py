"""ollama.py — E25 S7: Ollama Modelfiles for the three release GGUFs, and the check that Ollama reproduces S6.

Why a generator and not hand-written files: each Modelfile has to repeat the base's chat template exactly as the model
was trained on it (oi.e21.prompts.stack_prompt: one user message, generation prompt, thinking off), the greedy settings
S6 gated on (spec.N_CTX, spec.N_PREDICT, temperature 0, seed 0), the stop tokens S6's check (c) expected, and the full
licence texts (Apache-2.0 for the weights delta, plus the base's own licence). `ollama push` redistributes the weights
and ollama.com shows only the Modelfile's LICENSE, so the full texts go in, not a pointer. Generated from one place, a
test can hold the committed files to the generator (tests/test_e25_ollama.py).

Templates. Each TEMPLATE renders a single user message to the same string S6 fed llama-server. The source of truth is
the token IDs in the S6 pre-check details (precheck-1/details.jsonl, `prompt_ids`), decoded with the base tokenizer:
  - Qwen3.5-9B (A):  <|im_start|>user\\n{u}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
  - granite-4.2-8b:  <|im_start|>system\\n{s or ""}<|im_end|>\\n<|im_start|>user\\n{u}<|im_end|>\\n
                     <|im_start|>assistant\\n<think></think>   (granite always writes the system turn, empty if none)
  - phi-4:           <|im_start|>user<|im_sep|>{u}<|im_end|><|im_start|>assistant<|im_sep|>
A system message, where given, is rendered the base's way. Multi-turn history is rendered plainly (prior assistant turns
closed with <|im_end|>); the models were trained and gated on single-turn extraction only.

Stops: exactly the S6 check (c) "expected" set per base (generation_config eos + the template's end token): <|im_end|>
for Qwen3.5 and granite, <|im_end|> and <|endoftext|> for phi-4. The engine's other end-of-generation tokens (e.g.
Qwen3.5's <|endoftext|>) come from the GGUF itself, as they did for llama-server in S6.
repeat_penalty is set to 1 because llama-server's /completion default is 1.0 (no penalty) and S6 used that; any other
value changes greedy argmax.

Licences: three LICENSE blocks, the full Apache-2.0 text (EXPORT-LICENSE), the base's own licence, and
the notice. The GGUF is a modified copy of the base weights (the LoRA merged in), and the notice's item (b) is where that
is said; Modelfile # comments are not kept by `ollama create`, so the notice has to be a LICENSE block to travel with it.
The notice block is a frozen copy of NOTICE.md as tested (ollama/frozen-NOTICE.md, the 9301fb7 text),
not the live NOTICE.md: the six Modelfiles stay byte for byte what hfverify, the rename record and the Ollama digests
were checked on (r029). NOTICE.md says that the Modelfiles carry an earlier text and that NOTICE.md applies.
After the launch the Modelfiles get the new text and a new push.

Thinking off (our choice after the first S7 run): Ollama 0.40.22 renders a model with the chat template
inside the GGUF instead of the Modelfile TEMPLATE when that template has more capabilities (server/images.go
shouldPreferChatTemplate). For Qwen3.5 and granite it does, and that template opens a "thinking" block unless the request
sets think false; the models were not trained for that block. So every run instruction (Modelfile header, cards,
README) says `ollama run ... --think=false` / API "think": false, which renders exactly the S6 prompt. Setting
OLLAMA_GO_TEMPLATE=1 on the Ollama server makes it use the TEMPLATE below instead, which gives the same prompt.

The check (`compare`): the 21 pre-check dev docs (3 per layout; spec.precheck_ids) go through Ollama's /api/generate
twice, with no request options, so the Modelfile's own settings are what is tested: once templated (the user message
with "think": false, exactly as the run instructions say, rendered by whichever template Ollama selects; /api/show's
template_source and capabilities are recorded) and once as the same-machine control (raw:true with target_prompt(), the S6 prompt
string). The PASS rule is about the template only, on one machine and one engine:
  - templated output == raw output, byte for byte, on all 21 docs; and
  - where Ollama returns the templated prompt's token IDs (`context`), they equal S6's pre-check prompt_ids.
Equality with S6's gated outputs (Metal, parallel 1 here vs CUDA L40S, parallel 4 in S6) is reported as information,
not as the pass test: engine numerics alone can change a greedy token. Whether `context` came back is recorded. A gap
is recorded, never hidden (plan S7). Dev split only. The report keeps no document or output text, only sha256s,
lengths and the first differing offset (the FATURA2 dev text stays out of git).

Usage:
  python -m oi.e25.ollama modelfiles --out <dir>        # writes Modelfile-<size>-<quant> (6 files)
  python -m oi.e25.ollama compare <adapter> <quant> --model <ollama name> --s6 <S6 output dir of that artefact>
         --out <report.json> [--host http://127.0.0.1:11434]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from oi.e25 import spec

RELEASE = Path(__file__).resolve().parents[2] / "release" / "fatura2"
# The public export moves these release files to its root under their usual names, so code that reads them looks there
# when the release copy is absent (in the private repo the release copy always exists).
AT_EXPORT_ROOT = {
    "EXPORT-LICENSE": "LICENSE",
    "EXPORT-NOTICE": "NOTICE",
    "EXPORT-README.md": "README.md",
    "EXPORT-CITATION.cff": "CITATION.cff",
    "EXPORT-CHANGELOG.md": "CHANGELOG.md",
}


def release_file(name: str) -> Path:
    p = RELEASE / name
    if p.exists() or name not in AT_EXPORT_ROOT:
        return p
    return RELEASE.parents[1] / AT_EXPORT_ROOT[name]


QUANTS = (
    "Q4_K_M",
    "Q8_0",
)  # Q4_K_M is the default (latest) tag: prereg "Ollama defaults to Q4_K_M if it passed"

# --- per base ------------------------------------------------------------------------------------------------------
TEMPLATES = {
    "a": (
        "{{- range $i, $_ := .Messages }}{{ $last := eq (len (slice $.Messages $i)) 1 }}\n"
        '{{- if eq .Role "system" }}<|im_start|>system\n{{ .Content }}<|im_end|>\n'
        '{{ else if eq .Role "user" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n'
        '{{ else if eq .Role "assistant" }}<|im_start|>assistant\n{{ .Content }}'
        "{{ if not $last }}<|im_end|>\n{{ end }}{{ end }}\n"
        '{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant\n<think>\n\n</think>\n\n{{ end }}{{ end }}'
    ),
    "granite": (
        '{{- $sys := "" }}{{ range .Messages }}{{ if eq .Role "system" }}{{ $sys = .Content }}{{ end }}{{ end -}}\n'
        "<|im_start|>system\n{{ $sys }}<|im_end|>\n"
        "{{ range $i, $_ := .Messages }}{{ $last := eq (len (slice $.Messages $i)) 1 }}\n"
        '{{- if eq .Role "user" }}<|im_start|>user\n{{ .Content }}<|im_end|>\n'
        '{{ else if eq .Role "assistant" }}<|im_start|>assistant\n<think></think>{{ .Content }}'
        "{{ if not $last }}<|im_end|>\n{{ end }}{{ end }}\n"
        '{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant\n<think></think>{{ end }}{{ end }}'
    ),
    "phi4": (
        "{{- range $i, $_ := .Messages }}{{ $last := eq (len (slice $.Messages $i)) 1 }}\n"
        '{{- if eq .Role "system" }}<|im_start|>system<|im_sep|>{{ .Content }}<|im_end|>\n'
        '{{- else if eq .Role "user" }}<|im_start|>user<|im_sep|>{{ .Content }}<|im_end|>\n'
        '{{- else if eq .Role "assistant" }}<|im_start|>assistant<|im_sep|>{{ .Content }}'
        "{{ if not $last }}<|im_end|>{{ end }}\n"
        "{{- end }}\n"
        '{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant<|im_sep|>{{ end }}\n'
        "{{- end }}"
    ),
}
STOPS = {
    "a": ("<|im_end|>",),
    "granite": ("<|im_end|>",),
    "phi4": ("<|im_end|>", "<|endoftext|>"),
}
BASE_LICENCE = {
    "a": "LICENSE-base-Qwen3.5-9B.txt",
    "granite": "LICENSE-base-granite-4.2-8b.txt",
    "phi4": "LICENSE-base-phi-4.txt",
}
NOTICE = "NOTICE.md"
# What the Modelfiles' notice block reads: NOTICE.md frozen at 9301fb7, the text the Modelfiles were tested with (see the
# docstring, Licences). tests/test_e25_ollama.py holds the copy to this hash.
NOTICE_MODELFILE = "ollama/frozen-NOTICE.md"
NOTICE_MODELFILE_SHA256 = "b63e35ed13950bc5b81b93629f0dee095e32f4654b1501b4562a263c72ce7254"
N_DOCS = 21  # len(spec.precheck_ids()): 3 dev docs for each of the 7 layouts (prereg E25-PRE)
PARAMS = (("temperature", "0"), ("seed", "0"), ("repeat_penalty", "1"))  # + num_ctx / num_predict from spec


def size_of(adapter: str) -> str:
    """'9B' / '8B' / '14B' from the release repo name (littleatomlabs/Littlo-Invoice-FATURA2-9B-v1.0)."""
    return spec.ADAPTERS[adapter].release_repo.split("FATURA2-", 1)[1].split("-", 1)[0]


def gguf_name(adapter: str, quant: str) -> str:
    return f"{spec.ADAPTERS[adapter].release_repo.split('/', 1)[1]}-{quant}.gguf"  # the name gguf.py writes


def ollama_name(adapter: str, quant: str) -> str:
    """littleatomlabs/littlo-invoice-fatura2-<size>, one tag per quant (latest = Q4_K_M at push time)."""
    return f"{spec.ORG}/{spec.FAMILY.lower()}-invoice-fatura2-{size_of(adapter).lower()}:{quant.lower()}"


def modelfile(adapter: str, quant: str) -> str:
    if quant not in QUANTS:
        raise ValueError(f"quant {quant}: want one of {QUANTS}")
    base = spec.ADAPTERS[adapter].base_key
    for name in ("EXPORT-LICENSE", BASE_LICENCE[base], NOTICE_MODELFILE):
        if '"""' in release_file(name).read_text(encoding="utf-8"):
            raise ValueError(f'{name} holds """, which would end the Modelfile LICENSE block')
    lines = [
        f"# Modelfile for {spec.ADAPTERS[adapter].release_repo.split('/', 1)[1]} ({quant}), Little Atom Labs.",
        f"# Run from the folder holding {gguf_name(adapter, quant)}:",
        f"#   ollama create {ollama_name(adapter, quant)} -f Modelfile-{size_of(adapter)}-{quant}",
        "# Run with thinking OFF:",
        f'#   ollama run {ollama_name(adapter, quant)} --think=false        (API: "think": false)',
        "# Without it, Ollama may render the chat template stored in the GGUF, which opens a 'thinking' block that this",
        "# model was not trained for. With think false, that template and the TEMPLATE below give the same prompt.",
        "# Fallback: OLLAMA_GO_TEMPLATE=1 on the Ollama server makes it use the TEMPLATE below.",
        "# Greedy settings and prompt format are those the release gates were measured with; the model is trained for",
        "# single-turn invoice header extraction (one user message holding the instruction and the page text).",
        f"FROM ./{gguf_name(adapter, quant)}",
        f'TEMPLATE """{TEMPLATES[base]}"""',
        *(f"PARAMETER {k} {v}" for k, v in PARAMS),
        f"PARAMETER num_ctx {spec.N_CTX}",
        f"PARAMETER num_predict {spec.N_PREDICT}",
        *(f'PARAMETER stop "{s}"' for s in STOPS[base]),
        f'LICENSE """{release_file("EXPORT-LICENSE").read_text(encoding="utf-8")}"""',
        f'LICENSE """{(RELEASE / BASE_LICENCE[base]).read_text(encoding="utf-8")}"""',
        f'LICENSE """{(RELEASE / NOTICE_MODELFILE).read_text(encoding="utf-8")}"""',
    ]
    return "\n".join(lines) + "\n"


def target_prompt(base: str, user: str) -> str:
    """The prompt S6 fed llama-server for one user message (oi.e21.prompts.stack_prompt, decoded from the S6 pre-check
    prompt_ids). The golden string the TEMPLATEs must render (tests) and the raw:true control's prompt (compare)."""
    return {
        "a": f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "granite": f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "phi4": f"<|im_start|>user<|im_sep|>{user}<|im_end|><|im_start|>assistant<|im_sep|>",
    }[base]


def write_modelfiles(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for a in spec.ADAPTERS:
        for q in QUANTS:
            p = out / f"Modelfile-{size_of(a)}-{q}"
            p.write_text(modelfile(a, q), encoding="utf-8")
            paths.append(p)
    return paths


# --- the S7 check ----------------------------------------------------------------------------------------------------
def _post(host: str, path: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(host + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local Ollama only)
        return json.loads(r.read())


def _get(host: str, path: str) -> dict:
    with urllib.request.urlopen(host + path, timeout=60) as r:  # noqa: S310
        return json.loads(r.read())


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def first_diff(a: str, b: str) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):  # unequal lengths are handled below
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_doc(resp: dict, s6_raw: str, prompt_ids: list[int], raw_resp: dict | None = None) -> dict:
    """One doc: Ollama's templated /api/generate response vs S6's gated output and pre-check prompt IDs, and vs the
    same-machine raw:true control. No text is kept."""
    out = resp.get("response", "")
    ctx = resp.get("context")
    ids_check = None if ctx is None else ctx[: len(prompt_ids)] == prompt_ids
    raw_out = None if raw_resp is None else raw_resp.get("response", "")
    return {
        "equal": out == s6_raw,
        "raw_equal": None if raw_out is None else out == raw_out,
        "raw_equal_s6": None if raw_out is None else raw_out == s6_raw,
        "context_returned": ctx is not None,
        "first_diff": first_diff(out, s6_raw),
        "len": len(out),
        "s6_len": len(s6_raw),
        "sha256": _sha(out),
        "s6_sha256": _sha(s6_raw),
        "done_reason": resp.get("done_reason"),
        "prompt_ids_equal": ids_check,
        "n_prompt_ids": len(prompt_ids),
        "prompt_eval_count": resp.get("prompt_eval_count"),
        "eval_count": resp.get("eval_count"),
    }


def _show(host: str, model: str) -> dict:
    """What Ollama says about the model: which template it renders with, and the capabilities it advertises."""
    d = _post(host, "/api/show", {"model": model})
    return {
        "ollama_show_details": d.get("details"),
        "template_source": d.get("template_source"),
        "capabilities": d.get("capabilities"),
    }


def compare(adapter: str, quant: str, model: str, s6: Path, host: str) -> dict:
    from oi.e25.infer import load_rows
    from oi.train.prompt_fatura import build_user_message

    rows, _ = load_rows("precheck", 0)  # the 21 pre-check dev docs, spec.precheck_ids order
    s6_raw = {r["doc_id"]: r["raw"] for r in map(json.loads, (s6 / "gated" / "predictions.jsonl").open())}
    ids = {
        r["doc_id"]: r["prompt_ids"] for r in map(json.loads, (s6 / "precheck-1" / "details.jsonl").open())
    }
    base = spec.ADAPTERS[adapter].base_key
    per = {}
    for r in rows:
        user = build_user_message(r["text"])
        resp = _post(host, "/api/generate", {"model": model, "prompt": user, "think": False, "stream": False})
        raw = _post(
            host,
            "/api/generate",
            {"model": model, "prompt": target_prompt(base, user), "raw": True, "stream": False},
        )
        per[r["doc_id"]] = compare_doc(resp, s6_raw[r["doc_id"]], ids[r["doc_id"]], raw)
    n_eq = sum(v["equal"] for v in per.values())
    n_raw = sum(bool(v["raw_equal"]) for v in per.values())
    id_flags = [v["prompt_ids_equal"] for v in per.values()]
    return {
        "schema": "e25_ollama_check_v4",
        "adapter": adapter,
        "quant": quant,
        "model": model,
        "modelfile_sha256": _sha(modelfile(adapter, quant)),
        "ollama_version": _get(host, "/api/version").get("version"),
        **_show(host, model),
        "n_docs": len(per),
        # Exactly the 21 pre-check docs, or no PASS (an empty or short run must not pass vacuously)
        "pass": len(per) == N_DOCS and n_raw == len(per) and not any(f is False for f in id_flags),
        "pass_rule": "21 docs; templated == raw (same machine) on every doc; prompt IDs == S6 wherever context is returned",
        "n_raw_equal": n_raw,
        "prompt_ids": "not returned" if all(f is None for f in id_flags) else sum(bool(f) for f in id_flags),
        "n_context_returned": sum(f is not None for f in id_flags),
        "info_metal_vs_cuda": {
            "n_templated_equal_s6": n_eq,
            "n_raw_equal_s6": sum(bool(v["raw_equal_s6"]) for v in per.values()),
        },
        "per_doc": per,
        "ended": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def chatcheck(adapter: str, quant: str, model: str, report: dict, host: str) -> dict:
    """`ollama run` talks to /api/chat, compare tests /api/generate. Send the same 21 docs as one user message
    each through /api/chat (think false, no options) and compare each output with the templated output's sha256 in the
    compare report of the same artefact; that report also says, per doc, whether templated == raw, so chat == raw is
    chat == templated and templated == raw on the same doc. PASS = all 21 chat == raw, and the report itself was a
    21-doc PASS for this model."""
    from oi.e25.infer import load_rows
    from oi.train.prompt_fatura import build_user_message

    rows, _ = load_rows("precheck", 0)
    want = {d: v["sha256"] for d, v in report["per_doc"].items()}
    raw_ok = {d: v.get("raw_equal") is True for d, v in report["per_doc"].items()}
    per = {}
    for r in rows:
        msg = {"role": "user", "content": build_user_message(r["text"])}
        resp = _post(host, "/api/chat", {"model": model, "messages": [msg], "think": False, "stream": False})
        out = (resp.get("message") or {}).get("content", "")
        eq = _sha(out) == want.get(r["doc_id"])
        per[r["doc_id"]] = {
            "equal_templated": eq,
            "equal_raw": eq and raw_ok.get(r["doc_id"], False),
            "sha256": _sha(out),
            "len": len(out),
        }
    n_eq = sum(v["equal_templated"] for v in per.values())
    n_raw = sum(v["equal_raw"] for v in per.values())
    ok_report = (
        report.get("pass") is True
        and report.get("n_docs") == N_DOCS
        and (report.get("adapter"), report.get("quant"), report.get("model")) == (adapter, quant, model)
    )
    return {
        "schema": "e25_ollama_chatcheck_v1",
        "adapter": adapter,
        "quant": quant,
        "model": model,
        "compare_report_pass": report.get("pass"),
        "n_docs": len(per),
        "n_chat_equal_generate": n_eq,
        "n_chat_equal_raw": n_raw,
        "pass": ok_report and len(per) == N_DOCS and n_raw == len(per),
        "per_doc": per,
        "ended": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modelfiles")
    m.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("adapter", choices=list(spec.ADAPTERS))
    c.add_argument("quant", choices=QUANTS)
    c.add_argument("--model", required=True)
    c.add_argument("--s6", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--host", default="http://127.0.0.1:11434")
    h = sub.add_parser("chatcheck")
    h.add_argument("adapter", choices=list(spec.ADAPTERS))
    h.add_argument("quant", choices=QUANTS)
    h.add_argument("--model", required=True)
    h.add_argument("--report", type=Path, required=True, help="the compare report of the same artefact")
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--host", default="http://127.0.0.1:11434")
    a = ap.parse_args(argv)
    if a.cmd == "chatcheck":
        rep = chatcheck(a.adapter, a.quant, a.model, json.loads(a.report.read_text(encoding="utf-8")), a.host)
        a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(
            f"{a.model}: chat {'PASS' if rep['pass'] else 'FAIL'}: /api/chat == /api/generate {rep['n_chat_equal_generate']}/{rep['n_docs']}, "
            f"chat == raw {rep['n_chat_equal_raw']}/{rep['n_docs']}"
        )
        return 0 if rep["pass"] else 1
    if a.cmd == "modelfiles":
        for p in write_modelfiles(a.out):
            print(p.name, _sha(p.read_text(encoding="utf-8"))[:12])
        return 0
    rep = compare(a.adapter, a.quant, a.model, a.s6, a.host)
    a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(
        f"{a.model}: {'PASS' if rep['pass'] else 'FAIL'}: templated == raw {rep['n_raw_equal']}/{rep['n_docs']}; "
        f"prompt IDs == S6: {rep['prompt_ids']}; info Metal vs CUDA: {rep['info_metal_vs_cuda']}"
    )
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
