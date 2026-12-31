"""test_e25_ollama.py — E25 S7: the committed Modelfiles equal the generator, carry S6's prompt format, greedy settings,
stops and full licence and notice texts, and the Ollama-vs-S6 check counts a gap as a gap.
Why: the Modelfile is what `ollama run` serves; a template, stop or penalty that differs from S6 changes the outputs
the release gates measured, and a LICENSE that is only a pointer would ship weights without the licence text. No Ollama,
model or dev text is needed here: compare() runs against stubbed HTTP and a tiny S6 folder.
The templates are RENDERED here by a small emulator of the Go text/template subset they use (trim
markers, range, if/else if, := vs = scoping, eq/ne/and/not/len/slice). It refuses anything outside that subset, so a
template change it cannot follow fails loudly instead of passing. Real Ollama rendering is checked by `compare`."""

import json
import re
from pathlib import Path

import pytest

from oi.e25 import ollama, spec

RELEASE = Path(__file__).resolve().parents[1] / "release" / "fatura2"
OUT = RELEASE / "ollama"


def test_committed_modelfiles_equal_generator(tmp_path):
    made = {p.name: p.read_text(encoding="utf-8") for p in ollama.write_modelfiles(tmp_path)}
    assert len(made) == 6
    # the folder also holds the frozen notice the Modelfiles read (ollama.NOTICE_MODELFILE), and nothing else
    assert sorted(p.name for p in OUT.iterdir()) == sorted([*made, Path(ollama.NOTICE_MODELFILE).name])
    for name, text in made.items():
        assert (OUT / name).read_text(encoding="utf-8") == text, (
            f"{name} differs from the generator: regenerate"
        )


@pytest.mark.parametrize("adapter", list(spec.ADAPTERS))
@pytest.mark.parametrize("quant", ollama.QUANTS)
def test_modelfile_settings(adapter, quant):
    mf = ollama.modelfile(adapter, quant)
    base = spec.ADAPTERS[adapter].base_key
    # FROM names the file gguf.py writes (release name + quant)
    assert f"FROM ./{ollama.gguf_name(adapter, quant)}\n" in mf
    assert ollama.gguf_name(adapter, quant).startswith("Littlo-Invoice-FATURA2-")
    # S6's greedy settings (infer.py: temperature 0, seed 0, n_predict, per-slot ctx; llama-server repeat_penalty 1.0)
    for line in (
        "temperature 0",
        "seed 0",
        "repeat_penalty 1",
        f"num_ctx {spec.N_CTX}",
        f"num_predict {spec.N_PREDICT}",
    ):
        assert f"\nPARAMETER {line}\n" in mf
    # stops = exactly S6 check (c)'s expected set: Qwen3.5 [248046], granite [100257], phi-4 both
    stops = [ln for ln in mf.splitlines() if ln.startswith("PARAMETER stop ")]
    want = {"a": ["<|im_end|>"], "granite": ["<|im_end|>"], "phi4": ["<|im_end|>", "<|endoftext|>"]}[base]
    assert stops == [f'PARAMETER stop "{s}"' for s in want]
    # full texts: Apache-2.0 (EXPORT-LICENSE), the base's own licence, and the notice (Apache-2.0 §4(b): modified
    # base) as frozen for the Modelfiles (ollama.NOTICE_MODELFILE)
    assert mf.count('LICENSE """') == 3
    for name in ("EXPORT-LICENSE", ollama.BASE_LICENCE[base], ollama.NOTICE_MODELFILE):
        assert f'LICENSE """{ollama.release_file(name).read_text(encoding="utf-8")}"""' in mf
    assert "modified copies of the base weights" in mf and "merged in" in mf  # NOTICE.md item (b), S8 wording
    assert mf.count('"""') == 8  # TEMPLATE + 3 LICENSE blocks, each opened and closed once


# --- a Go text/template subset renderer (only what the TEMPLATEs use) ------------------------------------------------
_ACTION = re.compile(r"\{\{(-\s)?(.*?)(\s-)?\}\}", re.S)
_TOK = re.compile(r'\(|\)|"[^"]*"|[^\s()]+')
_WS = " \t\r\n"


def _lex(t):
    """[(kind, text)] with Go's trim markers applied: '{{- ' trims the whitespace before, ' -}}' the whitespace after."""
    out, pos, trim_next = [], 0, False
    for m in _ACTION.finditer(t):
        text = t[pos : m.start()]
        if trim_next:
            text = text.lstrip(_WS)
        if m.group(1):
            text = text.rstrip(_WS)
        out += [("text", text), ("act", m.group(2).strip())]
        pos, trim_next = m.end(), bool(m.group(3))
    tail = t[pos:]
    return [*out, ("text", tail.lstrip(_WS) if trim_next else tail)]


def _parse(toks, i, closers):
    """Nodes up to an action in closers ('end', 'else'); returns (nodes, index of that action, or len at top level)."""
    nodes = []
    while i < len(toks):
        kind, x = toks[i]
        if kind == "text":
            nodes.append(("text", x))
        elif x == "end" or x == "else" or x.startswith("else if "):
            assert x.split(" ")[0] in closers, f"unexpected {{{{ {x} }}}}"
            return nodes, i
        elif x.startswith("if "):
            branches, cond = [], x[3:]
            while True:
                body, i = _parse(toks, i + 1, ("end", "else"))
                assert i < len(toks), "unclosed if"
                branches.append((cond, body))
                act = toks[i][1]
                if act == "end":
                    break
                if act == "else":
                    body, i = _parse(toks, i + 1, ("end",))
                    branches.append((None, body))
                    break
                cond = act[len("else if ") :]
            nodes.append(("if", branches))
        elif x.startswith("range "):
            m = re.fullmatch(r"range (?:(\$\w+), (\$\w+) := )?(.+)", x)
            assert m, x
            body, i = _parse(toks, i + 1, ("end",))
            assert i < len(toks), "unclosed range"
            nodes.append(("range", (m.group(1), m.group(2), m.group(3), body)))
        elif re.fullmatch(r"\$\w+ :?= .+", x):
            name, op, expr = x.split(" ", 2)
            nodes.append(("decl" if op == ":=" else "assign", (name, expr)))
        else:
            nodes.append(("out", x))
        i += 1
    assert not closers, "unclosed block"
    return nodes, i


_FUNCS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "and": lambda a, b: bool(a) and bool(b),
    "not": lambda a: not a,
    "len": len,
    "slice": lambda xs, i: xs[i:],
}


def _eval(expr, dot, scopes, root):
    toks = _TOK.findall(expr)

    def term(k):
        t = toks[k]
        if t == "(":
            depth, j = 1, k + 1
            while depth:
                depth += {"(": 1, ")": -1}.get(toks[j], 0)
                j += 1
            return _eval(" ".join(toks[k + 1 : j - 1]), dot, scopes, root), j
        if t.startswith('"'):
            return t[1:-1], k + 1
        if t.isdigit():
            return int(t), k + 1
        if t.startswith("$."):
            return root[t[2:]], k + 1
        if t.startswith("$"):
            for sc in reversed(scopes):
                if t in sc:
                    return sc[t], k + 1
            raise AssertionError(f"undefined {t}")
        if t.startswith("."):
            return dot[t[1:]], k + 1
        raise AssertionError(f"unsupported term {t}")

    if toks[0] in _FUNCS:
        args, k = [], 1
        while k < len(toks):
            v, k = term(k)
            args.append(v)
        return _FUNCS[toks[0]](*args)
    v, k = term(0)
    assert k == len(toks), f"unsupported expression {expr}"
    return v


def _run(nodes, dot, scopes, root, out):
    for kind, x in nodes:
        if kind == "text":
            out.append(x)
        elif kind == "out":
            out.append(str(_eval(x, dot, scopes, root)))
        elif kind == "decl":
            scopes[-1][x[0]] = _eval(x[1], dot, scopes, root)
        elif kind == "assign":
            for sc in reversed(scopes):
                if x[0] in sc:
                    sc[x[0]] = _eval(x[1], dot, scopes, root)
                    break
            else:
                raise AssertionError(f"assign to undeclared {x[0]}")
        elif kind == "if":
            for cond, body in x:
                if cond is None or _eval(cond, dot, scopes, root):
                    _run(body, dot, [*scopes, {}], root, out)  # a variable declared in a block ends with it
                    break
        elif kind == "range":
            iv, ev, expr, body = x
            for i, el in enumerate(_eval(expr, dot, scopes, root)):
                _run(body, el, [*scopes, {iv: i, ev: el} if iv else {}], root, out)


def render(template, messages):
    nodes, _ = _parse(_lex(template), 0, ())
    root = {"Messages": [{"Role": r, "Content": c} for r, c in messages]}
    out = []
    _run(nodes, root, [{}], root, out)
    return "".join(out)


U1 = "Extract the header fields.\n\nINVOICE  No 7\n Total 5 $ "  # newlines and edge spaces, as in real pages
U2, S, A1 = "second", "be brief", '{"fields": {}}'


@pytest.mark.parametrize("base", ["a", "granite", "phi4"])
def test_render_single_user_equals_s6_prompt(base):
    assert render(ollama.TEMPLATES[base], [("user", U1)]) == ollama.target_prompt(base, U1)


def test_target_prompt_matches_decoded_s6():
    """target_prompt's frame, written out from S6's pre-check prompt_ids decoded with each base tokenizer."""
    assert (
        ollama.target_prompt("a", "u")
        == "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert ollama.target_prompt("granite", "u") == (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert (
        ollama.target_prompt("phi4", "u")
        == "<|im_start|>user<|im_sep|>u<|im_end|><|im_start|>assistant<|im_sep|>"
    )


def test_render_system_and_multi_turn():
    t, tp = ollama.TEMPLATES, ollama.target_prompt
    assert render(t["a"], [("system", S), ("user", U1)]) == f"<|im_start|>system\n{S}<|im_end|>\n" + tp(
        "a", U1
    )
    assert render(t["granite"], [("system", S), ("user", U1)]) == tp("granite", U1).replace(
        "<|im_start|>system\n<|im_end|>", f"<|im_start|>system\n{S}<|im_end|>"
    )
    assert render(
        t["phi4"], [("system", S), ("user", U1)]
    ) == f"<|im_start|>system<|im_sep|>{S}<|im_end|>" + tp("phi4", U1)
    turns = [("user", U1), ("assistant", A1), ("user", U2)]
    assert render(t["a"], turns) == (
        f"<|im_start|>user\n{U1}<|im_end|>\n<|im_start|>assistant\n{A1}<|im_end|>\n" + tp("a", U2)
    )
    assert render(t["granite"], turns) == (
        f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{U1}<|im_end|>\n<|im_start|>assistant\n<think></think>{A1}"
        f"<|im_end|>\n<|im_start|>user\n{U2}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert render(t["phi4"], turns) == (
        f"<|im_start|>user<|im_sep|>{U1}<|im_end|><|im_start|>assistant<|im_sep|>{A1}<|im_end|>"
        + tp("phi4", U2)
    )


def test_renderer_follows_go_rules():
    """The emulator itself: trim markers, := shadowing inside a block, = assigning the outer variable, refusals."""
    assert render("x\n{{- $v := 1 }}{{ $v }}\n {{- $v }} \n{{- $v -}} \n y", []) == "x111y"
    assert render('{{ $s := "o" }}{{ if eq 1 1 }}{{ $s := "i" }}{{ end }}{{ $s }}', []) == "o"
    assert render('{{ $s := "o" }}{{ if eq 1 1 }}{{ $s = "i" }}{{ end }}{{ $s }}', []) == "i"
    for bad in ("{{ .Messages | len }}", "{{ if eq 1 1 }}open", "{{ end }}", "{{ $u = 1 }}"):
        with pytest.raises(AssertionError):
            render(bad, [])


def test_names():
    assert [ollama.size_of(a) for a in spec.ADAPTERS] == ["9B", "8B", "14B"]
    assert (
        ollama.ollama_name("e22-phi4-stack-d", "Q4_K_M") == "littleatomlabs/littlo-invoice-fatura2-14b:q4_k_m"
    )
    with pytest.raises(ValueError):
        ollama.modelfile("a-v1-f", "BF16")


def test_first_diff():
    assert ollama.first_diff("abc", "abc") is None
    assert ollama.first_diff("abX", "abc") == 2
    assert ollama.first_diff("ab", "abc") == 2


def test_compare_doc_keeps_no_text():
    r = ollama.compare_doc(
        {"response": '{"f": 1}', "done_reason": "stop", "context": [1, 2, 3, 9]},
        '{"f": 1}',
        [1, 2, 3],
        {"response": '{"f": 1}'},
    )
    assert r["equal"] and r["prompt_ids_equal"] and r["first_diff"] is None
    assert r["raw_equal"] and r["raw_equal_s6"] and r["context_returned"]
    assert '{"f": 1}' not in json.dumps(r)
    r = ollama.compare_doc({"response": '{"f": 2}'}, '{"f": 1}', [1, 2])
    assert not r["equal"] and r["first_diff"] == 6 and r["prompt_ids_equal"] is None
    assert r["raw_equal"] is None and not r["context_returned"]


def _s6(tmp_path, raws, ids):
    for sub in ("gated", "precheck-1"):
        (tmp_path / sub).mkdir()
    (tmp_path / "gated" / "predictions.jsonl").write_text(
        "".join(json.dumps({"doc_id": d, "raw": r}) + "\n" for d, r in raws.items())
    )
    (tmp_path / "precheck-1" / "details.jsonl").write_text(
        "".join(json.dumps({"doc_id": d, "prompt_ids": i}) + "\n" for d, i in ids.items())
    )
    return tmp_path


@pytest.mark.parametrize("gap", [False, True])
def test_compare_counts_gaps(tmp_path, monkeypatch, gap):
    import oi.e25.infer as infer

    rows = [{"doc_id": "T1_Instance0", "text": "page one"}, {"doc_id": "T2_Instance0", "text": "page two"}]
    monkeypatch.setattr(infer, "load_rows", lambda kind, limit: (rows, {}))
    s6 = _s6(tmp_path, {"T1_Instance0": "A", "T2_Instance0": "B"}, {"T1_Instance0": [5], "T2_Instance0": [6]})
    sent = []

    def post(host, path, body, timeout=1800):
        if path == "/api/show":
            return {
                "details": {"quantization_level": "Q4_K_M"},
                "template_source": "gguf_chat_template",
                "capabilities": ["completion"],
            }
        sent.append(body)
        out = "A" if "page one" in body["prompt"] else "B"
        if body.get("raw"):  # the same-machine control: the S6 prompt string, no template
            assert body["prompt"].startswith("<|im_start|>user\n") and body["prompt"].endswith("</think>\n\n")
            return {"response": out, "done_reason": "stop"}
        return {
            "response": out + ("x" if gap and out == "B" else ""),
            "done_reason": "stop",
            "context": [5 if out == "A" else 6, 7],
        }

    monkeypatch.setattr(ollama, "_post", post)
    monkeypatch.setattr(ollama, "_get", lambda host, path: {"version": "0.40.22"})
    monkeypatch.setattr(
        ollama, "N_DOCS", 2
    )  # the stub has 2 docs; the real rule is 21 (test_n_docs_is_precheck_size)
    rep = ollama.compare("a-v1-f", "Q4_K_M", "m", s6, "http://x")
    # no request options on either call: the Modelfile's own settings are what is tested
    # the templated call sets think false, as the run instructions say; the raw control needs no think
    assert [set(b) for b in sent] == [
        {"model", "prompt", "think", "stream"},
        {"model", "prompt", "raw", "stream"},
    ] * 2
    assert all(b["think"] is False for b in sent if "think" in b)
    assert rep["template_source"] == "gguf_chat_template" and rep["capabilities"] == ["completion"]
    assert rep["n_docs"] == 2 and rep["prompt_ids"] == 2 and rep["ollama_version"] == "0.40.22"
    # the pass test is the template on one machine; equality with S6 (Metal vs CUDA) is information only
    assert rep["n_raw_equal"] == (1 if gap else 2) and rep["pass"] is (not gap)
    assert rep["info_metal_vs_cuda"] == {"n_templated_equal_s6": 1 if gap else 2, "n_raw_equal_s6": 2}
    assert rep["n_context_returned"] == 2


@pytest.mark.parametrize("case", ["numerics", "ids", "no_context"])
def test_compare_pass_rule(tmp_path, monkeypatch, case):
    """numerics: Ollama differs from S6 but templated == raw -> PASS (Metal vs CUDA is information).
    ids: templated == raw but the returned prompt IDs differ from S6's -> FAIL (the template rendered differently).
    no_context: no IDs come back -> the pass rests on templated == raw, and that is recorded."""
    import oi.e25.infer as infer

    monkeypatch.setattr(
        infer, "load_rows", lambda kind, limit: ([{"doc_id": "T1_Instance0", "text": "p"}], {})
    )
    s6 = _s6(tmp_path, {"T1_Instance0": "S6"}, {"T1_Instance0": [5, 6]})

    def post(host, path, body, timeout=1800):
        if path == "/api/show":
            return {}
        r = {"response": "laptop"}
        if not body.get("raw") and case != "no_context":
            r["context"] = [5, 6, 9] if case != "ids" else [5, 7, 9]
        return r

    monkeypatch.setattr(ollama, "_post", post)
    monkeypatch.setattr(ollama, "_get", lambda host, path: {})
    monkeypatch.setattr(ollama, "N_DOCS", 1)
    rep = ollama.compare("a-v1-f", "Q8_0", "m", s6, "http://x")
    assert rep["info_metal_vs_cuda"]["n_templated_equal_s6"] == 0
    assert rep["pass"] is (case != "ids")
    assert rep["n_context_returned"] == (0 if case == "no_context" else 1)


def test_n_docs_is_precheck_size():
    assert ollama.N_DOCS == len(spec.precheck_ids()) == 21


@pytest.mark.parametrize("n", [0, 1])
def test_short_run_does_not_pass(tmp_path, monkeypatch, n):
    """Fewer than 21 compared docs is no PASS, even when every compared doc agrees (0 docs: vacuous)."""
    import oi.e25.infer as infer

    rows = [{"doc_id": "T1_Instance0", "text": "p"}][:n]
    monkeypatch.setattr(infer, "load_rows", lambda kind, limit: (rows, {}))
    s6 = _s6(tmp_path, {"T1_Instance0": "x"}, {"T1_Instance0": [5]})
    monkeypatch.setattr(
        ollama, "_post", lambda host, path, body, timeout=1800: {"response": "x", "context": [5]}
    )
    monkeypatch.setattr(ollama, "_get", lambda host, path: {})
    rep = ollama.compare("a-v1-f", "Q4_K_M", "m", s6, "http://x")
    assert rep["n_docs"] == n and rep["pass"] is False


@pytest.mark.parametrize("passed", [True, False])
def test_main_exit_code(tmp_path, monkeypatch, passed):
    """`compare` exits 0 only on PASS (the S7 run script and its record read the exit code)."""
    rep = {"pass": passed, "n_raw_equal": 21, "n_docs": 21, "prompt_ids": 21, "info_metal_vs_cuda": {}}
    monkeypatch.setattr(ollama, "compare", lambda *a: rep)
    out = tmp_path / "r.json"
    rc = ollama.main(
        ["compare", "a-v1-f", "Q4_K_M", "--model", "m", "--s6", str(tmp_path), "--out", str(out)]
    )
    assert rc == (0 if passed else 1)
    assert json.loads(out.read_text())["pass"] is passed


CARDS = {
    "a-v1-f": "MODEL_CARD-a-v1-f.md",
    "granite-stack-d": "MODEL_CARD-granite-stack-d.md",
    "e22-phi4-stack-d": "MODEL_CARD-phi-4-stack-d.md",
}


def _first_code_blocks(text, n=2):
    return re.findall(r"```bash\n(.*?)```", text, re.S)[:n]


@pytest.mark.parametrize("adapter", list(spec.ADAPTERS))
def test_think_false_is_the_first_instruction(adapter):
    """--think=false is in the first commands each card's How-to-use shows, with the API form and the reason."""
    card = (RELEASE / CARDS[adapter]).read_text(encoding="utf-8")
    how = card.split("## How to use\n", 1)[1]
    assert how.startswith("### Ollama")
    name = ollama.ollama_name(adapter, "Q4_K_M").split(":")[0]
    cli, api = _first_code_blocks(how)
    assert cli.splitlines()[1] == f"ollama run {name} --think=false < prompt.txt"
    assert f"jq -Rs '{{model: \"{name}\", prompt: ., think: false, stream: false}}' prompt.txt" in api
    assert "thinking" in how.split("```", 1)[0]  # the why, before the commands


def test_readme_and_modelfile_headers_say_think_false():
    readme = ollama.release_file("EXPORT-README.md").read_text(encoding="utf-8")
    cli, api = _first_code_blocks(readme)
    assert (
        cli.splitlines()[1]
        == "ollama run littleatomlabs/littlo-invoice-fatura2-9b --think=false < prompt.txt"
    )
    assert "think: false" in api
    for a in spec.ADAPTERS:
        for q in ollama.QUANTS:
            head = ollama.modelfile(a, q).split("\nFROM ", 1)[0]
            assert f"ollama run {ollama.ollama_name(a, q)} --think=false" in head
            assert 'API: "think": false' in head and "OLLAMA_GO_TEMPLATE=1" in head


# A page that a shell would change or run if it ever read it: a $ amount, a command in backticks and in $(...), a quote,
# a backslash, a leading dash; and a trailing newline in the file, which the training prompt does not have.
HOSTILE = "INVOICE NO 7\nTOTAL $45.10 `touch BACKTICK_RAN` $(touch SUBST_RAN)\nit's \\n -n\n"


def _stub(bin_dir: Path, name: str) -> None:
    """A stand-in for ollama or curl: saves its arguments and stdin, prints nothing else."""
    f = bin_dir / name
    f.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "$OUT/{name}.argv"\ncat > "$OUT/{name}.stdin"\n')
    f.chmod(0o755)


def _run_block(block: str, shell: str, tmp_path: Path) -> Path:
    """Run a card's command block in a real shell, in a fresh folder holding invoice.txt, with stand-ins on PATH."""
    import shutil
    import subprocess

    if not shutil.which(shell):
        pytest.skip(f"{shell} not installed")
    work = tmp_path / shell
    (work / "bin").mkdir(parents=True)
    (work / "invoice.txt").write_text(HOSTILE, encoding="utf-8")
    for n in ("ollama", "curl", "hf"):
        _stub(work / "bin", n)
    env = {"PATH": f"{work / 'bin'}:/usr/bin:/bin:/opt/homebrew/bin", "OUT": str(work), "HOME": str(work)}
    r = subprocess.run(
        [shutil.which(shell), "-c", block],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 0, r.stderr
    assert not (work / "BACKTICK_RAN").exists() and not (work / "SUBST_RAN").exists()
    return work


@pytest.mark.parametrize("doc", [*CARDS.values(), "EXPORT-README.md"])
@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_run_commands_send_the_trained_prompt(doc, shell, tmp_path):
    """Each card's commands, run in a real shell against stand-ins, send build_user_message(page) with thinking off to
    the right model, and the shell never reads the page."""
    import shutil

    from oi.train.prompt_fatura import build_user_message

    adapter = next((a for a, f in CARDS.items() if f == doc), "a-v1-f")
    name = ollama.ollama_name(adapter, "Q4_K_M").split(":")[0]
    want = build_user_message(HOSTILE.rstrip("\n"))
    cli, api = _first_code_blocks(ollama.release_file(doc).read_text(encoding="utf-8"))
    w = _run_block(cli, shell, tmp_path)
    assert (w / "prompt.txt").read_text(encoding="utf-8") == want
    assert (w / "ollama.argv").read_text().splitlines() == ["run", name, "--think=false"]
    assert (w / "ollama.stdin").read_text(encoding="utf-8") == want
    if shutil.which("jq") is None:
        pytest.skip("jq not installed: the API line was not run")
    w = _run_block(cli.splitlines()[0] + "\n" + api, shell, tmp_path / "api")
    body = json.loads((w / "curl.stdin").read_text(encoding="utf-8"))
    assert body == {"model": name, "prompt": want, "think": False, "stream": False}
    assert (w / "curl.argv").read_text().splitlines() == [
        "-s",
        "http://localhost:11434/api/generate",
        "-d",
        "@-",
    ]


@pytest.mark.parametrize("case", ["equal", "drift", "report_failed", "raw_differs"])
def test_chatcheck(monkeypatch, case):
    """/api/chat (what `ollama run` uses) must give the compare report's templated output on every doc."""
    import oi.e25.infer as infer

    rows = [{"doc_id": "T1_Instance0", "text": "p"}]
    monkeypatch.setattr(infer, "load_rows", lambda kind, limit: (rows, {}))
    monkeypatch.setattr(ollama, "N_DOCS", 1)
    sent = []

    def post(host, path, body, timeout=1800):
        sent.append((path, body))
        return {"message": {"role": "assistant", "content": "x" if case != "drift" else "y"}}

    monkeypatch.setattr(ollama, "_post", post)
    report = {
        "pass": case != "report_failed",
        "n_docs": 1,
        "adapter": "a-v1-f",
        "quant": "Q4_K_M",
        "model": "m",
        "per_doc": {"T1_Instance0": {"sha256": ollama._sha("x"), "raw_equal": case != "raw_differs"}},
    }
    rep = ollama.chatcheck("a-v1-f", "Q4_K_M", "m", report, "http://x")
    path, body = sent[0]
    assert (
        path == "/api/chat"
        and body["think"] is False
        and set(body) == {"model", "messages", "think", "stream"}
    )
    from oi.train.prompt_fatura import build_user_message

    assert body["messages"] == [{"role": "user", "content": build_user_message("p")}]
    assert rep["pass"] is (case == "equal")
    assert rep["n_chat_equal_generate"] == (0 if case == "drift" else 1)
    assert rep["n_chat_equal_raw"] == (1 if case in ("equal", "report_failed") else 0)


def _chat_stub(monkeypatch, n_rows, n_docs=2):
    """chatcheck on n_rows pre-check docs whose chat outputs all match a report that passed for this model."""
    import oi.e25.infer as infer

    rows = [{"doc_id": f"T{i}_Instance0", "text": "p"} for i in range(n_rows)]
    monkeypatch.setattr(infer, "load_rows", lambda kind, limit: (rows, {}))
    monkeypatch.setattr(ollama, "N_DOCS", n_docs)
    monkeypatch.setattr(ollama, "_post", lambda host, path, body, timeout=1800: {"message": {"content": "x"}})
    per = {r["doc_id"]: {"sha256": ollama._sha("x"), "raw_equal": True} for r in rows}
    return {
        "pass": True,
        "n_docs": n_docs,
        "adapter": "a-v1-f",
        "quant": "Q4_K_M",
        "model": "m",
        "per_doc": per,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        (None, None),
        ("model", "other"),
        ("adapter", "granite-stack-d"),
        ("quant", "Q8_0"),
        ("n_docs", 1),
        ("pass", None),
    ],
)
def test_chatcheck_report_gate(monkeypatch, field, value):
    """The compare report must be a full-size PASS for the same adapter, quant and model (C1, C2)."""
    report = _chat_stub(monkeypatch, 2)
    if field:
        report[field] = value
    assert ollama.chatcheck("a-v1-f", "Q4_K_M", "m", report, "http://x")["pass"] is (field is None)


@pytest.mark.parametrize("n_rows", [0, 1])
def test_chatcheck_short_run_does_not_pass(monkeypatch, n_rows):
    """Fewer docs than N_DOCS never passes, even with all of them equal (C5)."""
    report = _chat_stub(monkeypatch, n_rows)
    rep = ollama.chatcheck("a-v1-f", "Q4_K_M", "m", report, "http://x")
    assert rep["n_chat_equal_raw"] == n_rows and rep["pass"] is False


@pytest.mark.parametrize("passed", [True, False])
def test_chatcheck_exit_code(tmp_path, monkeypatch, passed):
    """`chatcheck` exits 0 only on PASS (C4)."""
    rep = {"pass": passed, "n_docs": 21, "n_chat_equal_generate": 21, "n_chat_equal_raw": 21}
    monkeypatch.setattr(ollama, "chatcheck", lambda *a: rep)
    (tmp_path / "r.json").write_text("{}", encoding="utf-8")
    args = [
        "chatcheck",
        "a-v1-f",
        "Q4_K_M",
        "--model",
        "m",
        "--report",
        str(tmp_path / "r.json"),
        "--out",
        str(tmp_path / "o.json"),
    ]
    assert ollama.main(args) == (0 if passed else 1)
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8")) == rep


def _docs_with_build_block():
    """Every text that shows the build-it-yourself block: the cards, the code README and the three GGUF READMEs."""
    from oi.e25 import hfcards

    out = [(a, ollama.release_file(f)) for a, f in CARDS.items()] + [
        ("a-v1-f", ollama.release_file("EXPORT-README.md"))
    ]
    out += [
        (a, RELEASE / "hf" / hfcards.gguf_repo(a).split("/", 1)[1] / hfcards.README) for a in spec.ADAPTERS
    ]
    return out


@pytest.mark.parametrize("i", range(7))
@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_build_block_then_run_block_in_one_shell(i, shell, tmp_path):
    """A reader who runs the build block and then the run commands, in one shell, must still send the
    invoice. The build block's cd must not move the shell away from invoice.txt (it runs in a subshell)."""
    from oi.train.prompt_fatura import build_user_message

    adapter, path = _docs_with_build_block()[i]
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(.*?)```", text, re.S)
    build = [b for b in blocks if "ollama create" in b]
    assert len(build) == 1, path.name
    run = blocks[0]
    (tmp_path / shell).mkdir(parents=True, exist_ok=True)
    w = _run_block(
        "mkdir -p littlo-" + ollama.size_of(adapter).lower() + "\n" + build[0] + run, shell, tmp_path
    )
    assert (w / "ollama.stdin").read_text(encoding="utf-8") == build_user_message(HOSTILE.rstrip("\n")), (
        path.name
    )
    assert (w / "ollama.argv").read_text().splitlines()[:2] == [
        "run",
        ollama.ollama_name(adapter, "Q4_K_M").split(":")[0],
    ]


def test_modelfile_notice_is_the_frozen_copy():
    """r029: the Modelfiles read a frozen copy of NOTICE.md, the 9301fb7 text they were tested with,
    so the six files stay as tested. The copy is held to its hash; NOTICE.md says the Modelfiles carry an earlier text and
    that NOTICE.md applies; the frozen copy still says the GGUFs are modified copies of the base weights (item (b))."""
    import hashlib

    frozen = RELEASE / ollama.NOTICE_MODELFILE
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == ollama.NOTICE_MODELFILE_SHA256
    text = frozen.read_text(encoding="utf-8")
    assert "modified copies of the base weights" in text and '"""' not in text
    notice = " ".join((RELEASE / ollama.NOTICE).read_text(encoding="utf-8").split())
    assert notice.endswith(
        "The Ollama Modelfiles carry an earlier text of this notice in their licence block. Where the two differ, this "
        "file applies."
    )
