"""hfverify.py — E25 S8: checks the rendered HF READMEs and card sections against the run manifests directly.

Why a separate module: hfcards.py builds its tables from helper rows (gate_rows, ollama_rows, _engine_line, ...). A check
that reuses those helpers only proves the generator agrees with itself, so a wrong helper (a flipped sign, a dropped
file row, two sha256s swapped, a wrong licence name) passes it. This module reads nothing from hfcards except the
rendered text it is given. It parses the Markdown and compares every value with the JSON it cites, or with the file on
disk:

- gate tables: the row labels; each row's manifest (its run ID names this adapter, its kind/quant match the label);
  dev F1 to 4 decimals; the signed ΔF1 recomputed as F1 − reference; the gate name, tolerance and PASS/FAIL verdict;
- the dev note: the document and template counts and the reference F1;
- the serving line: engine version, temperature, seed, context and new-token limit, from each manifest's own config;
- the llama.cpp tag and commit named in the statement;
- file tables: exactly the manifest's files (merged) or the two GGUFs plus the two Modelfiles that load them (GGUF), with
  bytes and sha256, no extra or missing row;
- the base licence: the kind named (Apache-2.0, MIT) must be the kind of the licence text it points to;
- every "Ollama x.y.z" named must be the version the S7 check manifests ran, each cited S7 manifest must be a pass
  for the GGUF in the same text, and the text must name the template S7 recorded (template_source);
- the "Always run with thinking off" paragraph (cards, GGUF READMEs, the code README) must give the reason that fits
  the template S7 recorded: a GGUF chat template opens a thinking block; our Modelfile's template has none;
- a second S7 version is allowed only if release/fatura2/OLLAMA-S7-RERUN-0.40.24.json passes and repeats exactly this
  text's two cited S7 manifests (same GGUF sha256, Modelfile, template source, and the same output on every page);
- the one later Ollama version allowed for the commands is the commands check's (release/fatura2/OLLAMA-COMMANDS-CHECK.json), only in
  the sentence "Tested with Ollama x.y.z." and only when the two command blocks after the run paragraph are, word for
  word, the commands that check ran for this model; a transformers chat-template sentence must name the version and
  result that record holds for this repo.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from oi.e25 import rename, spec

CODE = spec.CODE_ROOT
RELEASE = CODE / "release" / "fatura2"

# The project's copyright line; the old owner line must not survive anywhere
COPYRIGHT = "Copyright 2026 Aravind S (Little Atom Labs)"
OLD_COPYRIGHT = "Copyright 2026 Little Atom Labs"


# No shipped text may still carry the draft banner; built from two parts so this file does not carry it either
BANNER = "Draft" + ", not published"
CODE_REPO = spec.CODE_REPO_URL
# The exact URL, not a prefix of a longer one ("…/littlo-x", "…/littlo2", "…/littlo/sub" all fail)
CODE_REPO_RX = re.compile(re.escape(CODE_REPO) + r"(?![\w-]|/\w)")


COMMANDS_CHECK = RELEASE / "OLLAMA-COMMANDS-CHECK.json"
S7_RERUN = RELEASE / "OLLAMA-S7-RERUN-0.40.24.json"


def rerun_version(s7: list[str]) -> str | None:
    """The rerun's Ollama version if its record repeats exactly these S7 manifests with equal results, else None."""
    if not s7 or not S7_RERUN.is_file():
        return None
    rec = json.loads(S7_RERUN.read_text(encoding="utf-8"))
    rows = {r["repeats_manifest"]: r for r in rec["rows"]}
    for rel in s7:
        r, m = rows.get(rel), _manifest(rel)
        if r is None or not (
            r["check_pass"] is True
            and r["chat_pass"] is True
            and r["n_docs"] == r["n_output_equal_0_40_22"] == r["n_chat_output_equal_0_40_22"] == m["n_docs"]
            and r["gguf_sha256"] == m["artefact"]["gguf_sha256"]
            and r["modelfile_sha256"] == m["artefact"]["modelfile_sha256"]
            and r["template_source"] == m["ollama"]["template_source"]
        ):
            return None
    return rec["ollama_version"] if rec.get("pass") is True else None


def commands_problems(where: str, text: str, model: str | None) -> tuple[list[str], str]:
    """The run commands' "Tested with Ollama x" sentence against the commands check record.

    Returns the problems and the text without that sentence, so the S7 version rule judges the rest. The record is read
    here, not taken from hfcards, so a generator that pasted other commands under the sentence fails."""
    rec = json.loads(COMMANDS_CHECK.read_text(encoding="utf-8"))
    sent = f"Tested with Ollama {rec['ollama_version']}."
    probs: list[str] = []
    if "We checked with transformers" in text:
        t = rec["chat_template_check"]
        m = re.search(r"We checked with transformers (\S+), on this folder", text)
        r = re.search(r'snapshot_download\(\s*"littleatomlabs/([^"]+)"', text)  # the call is wrapped
        r = r[1] if r else None
        warn = "Without `enable_thinking=False` the template opens a thinking block" in text
        if (
            m is None
            or m[1] != t["transformers"]
            or t["equals_training_prompt_text_and_ids"].get(r) is not True
            or warn != (t["default_call_equals_training"].get(r) is False)
            or rec.get("pass") is not True
        ):
            probs.append(f"{where}: the chat-template sentence does not match {COMMANDS_CHECK.name} for {r}")
    if sent not in text:
        return probs, text
    if model is None or rec.get("pass") is not True or text.count(sent) != 1:
        return probs + [f"{where}: '{sent}' without a passing commands check for one model"], text
    from oi.train.prompt_fatura import INSTRUCTION

    c, fill = rec["commands"], {"model": model, "instruction": INSTRUCTION}
    want = [
        c["prompt_file"].format(**fill) + "\n" + c["run"].format(**fill) + "\n",
        c["api_jq"].format(**fill) + "\n",
    ]
    i = text.find("Always run with thinking off")
    got = re.findall(r"```bash\n(.*?)```", text[max(i, 0) :], re.S)[:2]
    if i < 0 or got != want or text.find(sent, i) < 0:
        probs.append(
            f"{where}: says '{sent}', but the command blocks after the run paragraph are not the ones it ran"
        )
    return probs, text.replace(sent, "")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_problems(name: str, text: str) -> list[str]:
    """The draft banner is gone, and a text that cites runs/manifests/ names the code repository those paths live in."""
    probs = []
    if BANNER in text:
        probs.append(f"{name}: still carries the draft banner")
    if "runs/manifests/" in text and not CODE_REPO_RX.search(text):
        probs.append(f"{name}: cites runs/manifests/ without naming the code repository {CODE_REPO}")
    return probs


def copyright_problems(name: str, text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)  # cards wrap the line after "Copyright"
    probs = []
    if OLD_COPYRIGHT in flat:
        probs.append(f"{name}: still says '{OLD_COPYRIGHT}'")
    if COPYRIGHT not in flat:
        probs.append(f"{name}: no '{COPYRIGHT}' line")
    return probs


LABEL = {"merged bf16": ("merged", "bf16"), "GGUF Q8_0": ("gguf", "Q8_0"), "GGUF Q4_K_M": ("gguf", "Q4_K_M")}
# Which gate rows each rendered text must carry, in order
WANT_LABELS = {
    "card": ["merged bf16", "GGUF Q8_0", "GGUF Q4_K_M"],
    "merged": ["merged bf16"],
    "gguf": ["GGUF Q8_0", "GGUF Q4_K_M"],
}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _manifest(rel: str) -> dict:
    return json.loads((CODE / rel).read_text(encoding="utf-8"))


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every Markdown table: (header cells, body rows). Escaped pipes (\\|) stay inside their cell."""
    out, lines = [], text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|(?:-+\|)+", lines[i + 1]):
            cells = lambda ln: [c.strip() for c in re.split(r"(?<!\\)\|", ln)[1:-1]]  # noqa: E731
            head, body = cells(lines[i]), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                body.append(cells(lines[i]))
                i += 1
            out.append((head, body))
        else:
            i += 1
    return out


def _licence_kind(path: Path) -> str | None:
    t = path.read_text(encoding="utf-8")
    if re.search(r"^\s*MIT License\s*$", t, re.M):
        return "MIT"
    if "Apache License" in t and "Version 2.0" in t:
        return "Apache-2.0"
    return None


def verify(adapter: str, kind: str, text: str) -> list[str]:
    """Problems in one rendered text (kind: card | merged | gguf); empty = every value matches its source."""
    where = f"{adapter} {kind}"
    probs: list[str] = copyright_problems(where, text) + freeze_problems(where, text)
    gate_tabs = [b for h, b in tables(text) if h and h[0] == "version"]
    if len(gate_tabs) != 1:
        return [f"{where}: expected one gate table, found {len(gate_tabs)}"]
    rows = gate_tabs[0]
    if [r[0] for r in rows] != WANT_LABELS[kind]:
        probs.append(f"{where}: gate rows {[r[0] for r in rows]} != {WANT_LABELS[kind]}")
    mans: dict[str, dict] = {}
    for r in rows:
        if len(r) != 6 or r[0] not in LABEL:
            probs.append(f"{where}: malformed gate row {r}")
            continue
        label, _, f1c, dc, gatec, src = r
        src = src.strip("`")
        m = _manifest(src)
        mans[label] = m
        a, e = m["artefact"], m["e25"]
        if Path(src).stem != m["run_id"] or not m["run_id"].startswith(f"E25-train-{adapter}-"):
            probs.append(f"{where} {label}: cites {src}, a manifest of another run or adapter")
        if (a["kind"], a["quant"]) != LABEL[label]:
            probs.append(f"{where} {label}: its manifest is {a['kind']} {a['quant']}")
        f1, ref, tol = m["metrics"]["official"]["f1"]["value"], e["reference_dev_f1"], e["tolerance"]
        d = f1 - ref
        if f1c != f"{f1:.4f}":
            probs.append(f"{where} {label}: dev F1 {f1c} != manifest {f1:.4f}")
        if dc != f"{d:+.4f}" or abs(abs(d) - e["abs_diff_f1"]) > 1e-12:
            probs.append(f"{where} {label}: ΔF1 {dc} != F1 − reference {d:+.4f}")
        g = re.fullmatch(r"(E25-[A-Z0-9]+): \\\|ΔF1\\\| ≤ ([0-9.]+), (PASS|FAIL)", gatec)
        verdict = "PASS" if abs(d) <= tol else "FAIL"
        if not g or (g[1], float(g[2]), g[3]) != (e["gate"], tol, verdict):
            probs.append(f"{where} {label}: gate cell {gatec!r} != {e['gate']} ≤ {tol}, {verdict}")
    if not mans:
        return probs

    # the dev note
    n = re.search(
        r"Dev split only \(([\d,]+) documents, (\d+) templates\): the adapter's own dev F1 is ([0-9.]+)", text
    )
    for label, m in mans.items():
        o = m["metrics"]["official"]
        want = (o["n_docs"], o["n_templates"], f"{m['e25']['reference_dev_f1']:.4f}")
        if o["n_docs"] != len(m["per_doc"]) or not n or (_num(n[1]), int(n[2]), n[3]) != want:
            probs.append(f"{where}: dev note {n[0] if n else None!r} != {want} ({label})")

    # the serving line and the llama.cpp build named in the statement (READMEs only; cards point to them)
    for label, m in mans.items() if kind != "card" else []:
        eng = m["config"]["engine"]
        if m["artefact"]["kind"] == "merged":
            s = re.search(
                r"served these files with vLLM ([\d.]+) \(temperature ([\d.]+), ([\d,]+)-token context, at most "
                r"([\d,]+) new tokens\)",
                text,
            )
            want = (eng["vllm"], eng["temperature"], eng["max_model_len"], eng["max_tokens"])
        else:
            s = re.search(
                r"served each file with llama\.cpp `llama-server` (v[\d.]+) \(temperature ([\d.]+), seed (\d+), "
                r"([\d,]+)-token context per slot, at most ([\d,]+) new tokens\)",
                text,
            )
            req, srv, lc = eng["request"], m["artefact"]["server"], m["artefact"]["llama_cpp"]
            want = (lc["tag"], req["temperature"], req["seed"], srv["ctx_per_slot"], req["n_predict"])
            if srv["seed"] != req["seed"]:
                probs.append(f"{where} {label}: server seed {srv['seed']} != request seed {req['seed']}")
            st = re.search(r"with llama\.cpp `(v[\d.]+)` \(commit `([0-9a-f]{7,40})`", text)
            if not st or st[1] != lc["tag"] or not lc["commit"].startswith(st[2]):
                probs.append(
                    f"{where}: statement's llama.cpp build {st[0] if st else None!r} != {lc['tag']} {lc['commit'][:9]}"
                )
        got = s and tuple(
            x if i == 0 else (float(x) if "." in x else _num(x)) for i, x in enumerate(s.groups())
        )
        if got != want:
            probs.append(f"{where} {label}: serving line {s[0] if s else None!r} != manifest {want}")

    # file tables (not in cards)
    if kind != "card":
        ftabs = [b for h, b in tables(text) if h == ["file", "bytes", "sha256"]]
        if len(ftabs) != 1:
            probs.append(f"{where}: expected one file table, found {len(ftabs)}")
        else:
            got_rows = [(r[0].strip("`"), _num(r[1]), r[2].strip("`")) for r in ftabs[0]]
            if kind == "merged":
                want_rows = {
                    (f["name"], f["bytes"], f["sha256"]) for f in mans["merged bf16"]["artefact"]["files"]
                }
            else:
                want_rows = set()
                for label in ("GGUF Q8_0", "GGUF Q4_K_M"):
                    a = dict(mans[label]["artefact"])
                    # Family rename: the shipped file is the gated one renamed; the record must prove that on its own terms
                    a.update(rename.gguf_entry(adapter, a["quant"], a))
                    want_rows.add((a["file"], a["bytes"], a["sha256"]))
                    mfs = [
                        p
                        for p in sorted((RELEASE / "ollama").glob("Modelfile-*"))
                        if re.search(
                            rf"^FROM \./{re.escape(a['file'])}$", p.read_text(encoding="utf-8"), re.M
                        )
                    ]
                    if len(mfs) != 1:
                        probs.append(f"{where}: {len(mfs)} Modelfiles load {a['file']}")
                    for p in mfs:
                        b = p.read_bytes()
                        want_rows.add((p.name, len(b), _sha(b)))
            if len(got_rows) != len(want_rows) or set(got_rows) != want_rows:
                extra = sorted(set(got_rows) - want_rows)
                missing = sorted(want_rows - set(got_rows))
                probs.append(
                    f"{where}: file table differs: extra {extra[:3]}, missing {missing[:3]}, rows {len(got_rows)} vs {len(want_rows)}"
                )

    # the base licence named
    for lic in re.finditer(r"`([^`]+)` is ([A-Za-z0-9.-]+); its licence text is `([^`]+)`", text):
        p = RELEASE / lic[3]
        kind_on_disk = _licence_kind(p) if p.is_file() else None
        if lic[2] != kind_on_disk:
            probs.append(f"{where}: says {lic[1]} is {lic[2]}, but {lic[3]} is {kind_on_disk}")

    # Ollama versions and the S7 manifests
    s7 = re.findall(r"`(runs/manifests/E25-train-s7-ollama-[^`]+\.json)`", text)
    model = None
    if s7:  # the size S7 checked, then the model of that size the commands check ran (S7 ran under the working name)
        size = re.search(r"-(\d+b):", _manifest(s7[0])["artefact"]["ollama_model"])[1]
        ran = json.loads(COMMANDS_CHECK.read_text(encoding="utf-8"))["models"]
        hit = [k.split(":")[0] for k in ran if k.endswith(f"-{size}:q4_k_m")]
        model = hit[0] if len(hit) == 1 else None
    cprobs, rest = commands_problems(where, text, model)
    probs += cprobs
    versions = set(re.findall(r"Ollama (\d+\.\d+\.\d+)", rest))
    # "ran on versions X and Y" names Ollama versions too
    versions |= {
        v for pair in re.findall(r"versions (\d+\.\d+\.\d+) and (\d+\.\d+\.\d+)", rest) for v in pair
    }
    if kind in ("gguf", "card") and len(s7) != 2:
        probs.append(f"{where}: cites {len(s7)} S7 manifests, expected 2")
    s7_versions = set()
    for rel in s7:
        m = _manifest(rel)
        a, q = m["artefact"], m["artefact"]["quant"]
        gm = mans.get(f"GGUF {q}")
        ok = (
            m["pass"] is True
            and all(leg["pass"] is True for leg in m["legs"].values())
            and m["n_docs"] == 21
            and a["adapter"] == adapter
            and gm is not None
            and a["gguf_sha256"] == gm["artefact"]["sha256"]
            and "superseded_by" not in m
        )
        if not ok:
            probs.append(f"{where}: {rel} is not a current passing 21-doc check of this text's {q} GGUF")
        # The Modelfile that ships must be the one this S7 run tested (byte-equal), or the Ollama line is stale
        mt = a.get("modelfile_tested", {})
        shipped = CODE / mt.get("path", "-")
        same = shipped.is_file() and _sha256(shipped) == mt.get("sha256")
        renamed = shipped.is_file() and rename.modelfile_ok(
            adapter, q, mt.get("sha256", "-"), shipped
        )  # family rename
        if not (same or renamed) or mt.get("sha256") != a.get("modelfile_sha256"):
            probs.append(f"{where}: {rel} tested a Modelfile other than the shipped {mt.get('path')}")
        s7_versions.add(m["ollama"]["version"])
    if kind in ("gguf", "card") and s7:
        size = re.search(r"-(\d+b):", _manifest(s7[0])["artefact"]["ollama_model"])[1].upper()
        probs += run_reason_problems(where, size, text)
    # the template S7 recorded, in the words this text uses (independent copy of the wording, on purpose)
    words = {
        "gguf_chat_template": "the chat template built into the GGUF",
        "go_template": "the template in our Modelfile",
    }
    for src in {_manifest(rel)["ollama"]["template_source"] for rel in s7}:
        if src not in words or words[src] not in text or any(w in text for k, w in words.items() if k != src):
            probs.append(f"{where}: the Ollama line does not name the template S7 recorded ({src})")
    again = rerun_version(s7)
    if again is not None:
        versions.discard(again)
    if versions and (len(s7_versions) != 1 or versions != s7_versions):
        probs.append(f"{where}: names Ollama {sorted(versions)}, the S7 checks ran {sorted(s7_versions)}")
    return probs


def _s7_sources() -> dict[str, str]:
    """Model size (9B, 8B, 14B) -> the template_source both S7 manifests of that model recorded."""
    out: dict[str, set] = {}
    for f in sorted((CODE / "runs" / "manifests").glob("E25-train-s7-ollama-*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if "superseded_by" in m:
            continue
        size = re.search(r"-(\d+b):", m["artefact"]["ollama_model"])[1].upper()
        out.setdefault(size, set()).add(m["ollama"]["template_source"])
    if any(len(v) != 1 for v in out.values()):
        raise ValueError(f"S7 manifests disagree on template_source within a model: {out}")
    return {k: v.pop() for k, v in out.items()}


def _run_paragraph(text: str) -> str | None:
    i = text.find("Always run with thinking off")
    if i < 0:
        return None
    para = re.split(r"\n\s*\n|```", text[i:], maxsplit=1)[0]
    return re.sub(r"\s+", " ", para)


GGUF_REASON = 'opens a "thinking" block'
OURS_REASON = "own template, which has no"


def run_reason_problems(name: str, size: str, text: str) -> list[str]:
    """One model's run paragraph (card or GGUF README) against the template S7 recorded for that size."""
    src = _s7_sources()[size]
    para = _run_paragraph(text)
    if para is None:
        return [f"{name}: no 'Always run with thinking off' paragraph"]
    if src == "gguf_chat_template":
        ok = GGUF_REASON in para and "Modelfile" not in para
    else:
        ok = OURS_REASON in para and "Modelfile" in para and GGUF_REASON not in para and "GGUF" not in para
    return (
        []
        if ok
        else [f"{name}: the thinking-off reason does not fit the template S7 recorded for the {size} ({src})"]
    )


def readme_reason_problems(text: str) -> list[str]:
    """The code README's per-size sentence: which sizes open a thinking block, which keep our template."""
    para = _run_paragraph(text) or ""
    srcs = _s7_sources()
    want_gguf = sorted(k for k, v in srcs.items() if v == "gguf_chat_template")
    want_ours = sorted(k for k, v in srcs.items() if v == "go_template")
    g = re.search(r'opens a "thinking" block for the (\d+B)(?: and (\d+B))? models?', para)
    o = re.search(r"renders the (\d+B)(?: and (\d+B))? with our own template", para)
    got_gguf = sorted(x for x in (g.groups() if g else ()) if x)
    got_ours = sorted(x for x in (o.groups() if o else ()) if x)
    if (got_gguf, got_ours) != (want_gguf, want_ours):
        return [
            f"README: thinking block for {got_gguf}, our template for {got_ours}; S7 recorded {want_gguf} / {want_ours}"
        ]
    return []
