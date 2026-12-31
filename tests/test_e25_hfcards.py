"""test_e25_hfcards.py — E25 S8 (HF READMEs, card sections), S9 (CITATION.cff) and S10 (CHANGELOG) checks.

Why: these files are the public face of the release, so every number must come from a gated manifest, the Apache-2.0 §4(b)
"merged in" statement and the text-only statement must be where the release rules put them, the licence
copies must be the recorded bytes, and the citation must match NOTICE.md. Offline: no network, no weights.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml
from huggingface_hub.repocard import metadata_load

from oi.e25 import hfcards, spec

ADAPTERS = list(spec.ADAPTERS)
RELEASE = hfcards.RELEASE


def test_generated_files_match_disk():
    for p, text in hfcards.outputs().items():
        assert p.read_text(encoding="utf-8") == text, f"{p.name}: run python -m oi.e25.hfcards write"


def test_s8_check_is_clean():
    assert hfcards.check() == []


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_gate_rows_are_the_manifests(adapter):
    rows = hfcards.gate_rows(adapter)
    assert [(r["kind"], r["quant"], r["gate"]) for r in rows] == list(spec.ARTEFACTS.values())
    for r in rows:
        m = json.loads((spec.CODE_ROOT / r["manifest"]).read_text(encoding="utf-8"))
        assert r["f1"] == m["metrics"]["official"]["f1"]["value"]
        assert r["ref"] == m["e25"]["reference_dev_f1"] == spec.reference(adapter)["dev_f1"]
        assert r["passed"] and abs(r["delta"]) <= spec.tolerance(r["gate"])


def _readmes(adapter):
    short = hfcards.repo(adapter).split("/", 1)[1]
    return {
        "merge": hfcards.HF / short / "merged" / hfcards.README,
        "quantized": hfcards.HF / f"{short}-GGUF" / hfcards.README,
        "adapter": RELEASE / hfcards.CARDS[adapter],
    }


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_front_matter_and_statements(adapter):
    """Front matter parses with huggingface_hub (local lint); merged/GGUF READMEs carry the Apache-2.0 §4(b) statement near the top; text only for -9B."""
    base = hfcards.base_of(adapter)
    for relation, p in _readmes(adapter).items():
        meta = metadata_load(p)
        assert meta["license"] == "apache-2.0" and meta["base_model"] == base.model
        assert meta["base_model_relation"] == relation
        text = p.read_text(encoding="utf-8")
        assert text.rstrip().endswith(hfcards.CONTACT)
        assert ("vision tower" in text) is (spec.ADAPTERS[adapter].base_key == "a")
        if relation != "adapter":
            body = text.split("\n---\n", 1)[1]
            assert hfcards.statement(adapter, gguf=relation == "quantized") in body.split("\n## ", 1)[0]
            assert f"@`{base.revision}`" in body
    gg = _readmes(adapter)["quantized"].read_text(encoding="utf-8")
    assert ("nextn" in gg) is (spec.ADAPTERS[adapter].base_key == "a")


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_tables_keep_their_columns(adapter):
    """A bare '|' inside a cell (e.g. |ΔF1|) would split it: every row of a table has its header's column count."""
    for p in _readmes(adapter).values():
        blocks, cur = [], []
        for ln in p.read_text(encoding="utf-8").splitlines() + [""]:
            if ln.startswith("|"):
                cur.append(ln)
            elif cur:
                blocks.append(cur)
                cur = []
        assert blocks, p.name
        for b in blocks:
            widths = {len(re.findall(r"(?<!\\)\|", ln)) for ln in b}
            assert len(widths) == 1, (p.name, b[0], widths)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_gguf_readme_runs_with_think_false_first(adapter):
    """The first commands are the tested file form (prompt file, then ollama run --think=false), with the version that
    ran them; the S7 version still names what the Ollama check used."""
    text = _readmes(adapter)["quantized"].read_text(encoding="utf-8")
    first, api, build = re.findall(r"```bash\n(.*?)```", text, re.S)[:3]
    name = hfcards.ollama.ollama_name(adapter, "Q4_K_M").split(":")[0]
    assert first.startswith("printf '%s\\n\\n%s' ")
    assert first.splitlines()[1] == f"ollama run {name} --think=false < prompt.txt"
    assert [first, api] == [c + "\n" for c in hfcards.run_commands(adapter)]
    assert "Tested with Ollama 0.40.24." in text
    where, q8 = hfcards.Q8_NOTE.get(adapter, ("", ""))
    assert (
        f"The Ollama check below ran{where} on versions {hfcards.OLLAMA_TESTED} and 0.40.24, with the same results on both.{q8}"
        in text
    )
    # only the 14B page warns that its q8_0 did not load on the two cloud machines (hardware measurement)
    assert ("did not load within Ollama 0.40.24's default 5-minute load limit" in text) == (
        adapter == "e22-phi4-stack-d"
    )
    # the build-it-yourself lines name this repo's own Q4_K_M file and Modelfile
    files = hfcards.repo_files(adapter)[hfcards.gguf_repo(adapter)]
    dl = build.splitlines()[0].split()
    assert dl[:3] == ["hf", "download", hfcards.gguf_repo(adapter)] and dl[3] in files and dl[4] in files
    assert (
        build.splitlines()[1]
        == f"(cd littlo-{hfcards.ollama.size_of(adapter).lower()} && ollama create {name} -f {dl[4]})"
    )


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_merged_readme_loads_by_local_path(adapter):
    """M2-load: never subfolder="merged" in code (it fails with peft installed); the M2 call with thinking off."""
    text = _readmes(adapter)["merge"].read_text(encoding="utf-8")
    code = "".join(re.findall(r"```python\n(.*?)```", text, re.S))
    assert "subfolder" not in code
    assert (
        f'local = snapshot_download(\n    "{hfcards.repo(adapter)}", allow_patterns=["merged/*", "LICENSE*", "NOTICE"]\n)\n'
        'path = local + "/merged"\n' in code
    )
    assert "enable_thinking=False" in code and "We have not run this loading code on this model" in text
    from oi.train.prompt_fatura import INSTRUCTION

    assert f"INSTRUCTION = {INSTRUCTION!r}" in code


def test_commands_record_rules():
    """hfverify: the later Ollama version only with the exact commands the record ran; M2 sentence = the record."""
    from oi.e25 import hfverify

    a = "a-v1-f"
    g, m = hfcards.gguf_readme(a), hfcards.merged_readme(a)
    assert hfverify.verify(a, "gguf", g) == [] and hfverify.verify(a, "merged", m) == []
    bad = [
        g.replace("--think=false < prompt.txt", "--think=false prompt.txt"),
        g.replace('"$(cat invoice.txt)"', "$(cat invoice.txt)"),
        g.replace("Tested with Ollama 0.40.24.", "Tested with Ollama 0.40.24. Tested with Ollama 0.40.24."),
    ]
    for t in bad:
        assert any("0.40.24" in p for p in hfverify.verify(a, "gguf", t)), t[:0]
    assert any("chat-template" in p for p in hfverify.verify(a, "merged", m.replace("5.22.2", "5.17.0")))
    no_warn = m.replace(
        " Without `enable_thinking=False` the template opens a thinking block this model was not trained for.",
        "",
    )
    assert any("chat-template" in p for p in hfverify.verify(a, "merged", no_warn))


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_repo_files_cover_licence_notice_base_licence(adapter):
    """S8: every repo of every kind carries LICENSE, NOTICE, its base licence and a README."""
    base_lic = hfcards.ollama.BASE_LICENCE[spec.ADAPTERS[adapter].base_key]
    layout = hfcards.repo_files(adapter)
    assert set(layout) == {hfcards.repo(adapter), hfcards.gguf_repo(adapter)}
    for files in layout.values():
        assert {hfcards.README, "LICENSE", "NOTICE", base_lic} <= set(files)
        for src in files.values():
            if src.startswith("release/"):
                assert hfcards.ollama.release_file(src.split("/", 2)[2]).is_file(), src
    ad = layout[hfcards.repo(adapter)]
    assert set(spec.MERGE_INPUTS) <= set(ad) and f"merged/{hfcards.README}" in ad
    assert "merged/model.safetensors.index.json" in ad
    assert not any(
        k.startswith("merged/adapter") for k in ad
    )  # PEFT and transformers never see each other's files


def test_licence_copies_are_the_recorded_bytes():
    notice = (RELEASE / "NOTICE.md").read_text(encoding="utf-8")
    for name, want in hfcards.BASE_LICENCE_SHA.items():
        assert hfcards._sha((RELEASE / name).read_bytes()) == want and want in notice
    assert (
        hfcards._sha(hfcards.ollama.release_file("EXPORT-LICENSE").read_bytes())
        == hfcards.LICENCE_FILES["LICENSE"][1]
    )


def test_check_catches_a_stray_number(monkeypatch):
    """A 4-decimal number in generated text that is not a manifest F1/ΔF1 is reported."""
    a = ADAPTERS[0]
    real = hfcards.gguf_readme
    monkeypatch.setattr(
        hfcards, "gguf_readme", lambda ad: real(ad).replace("Dev split only", "0.1234 Dev split only")
    )
    probs = hfcards.check()
    assert any("0.1234 is not a manifest value" in p for p in probs)
    assert any("differs from the generator" in p for p in probs) and a


def test_check_catches_a_missing_statement(monkeypatch):
    real = hfcards.merged_readme
    monkeypatch.setattr(hfcards, "merged_readme", lambda ad: real(ad).replace(" merged in.", " merged."))
    assert any("'merged in' statement is missing" in p for p in hfcards.check())


def test_card_section_is_idempotent():
    for a in ADAPTERS:
        text = (RELEASE / hfcards.CARDS[a]).read_text(encoding="utf-8")
        assert hfcards.with_card_section(a, text) == text
        assert text.count(hfcards.BEGIN) == 1 and text.index(hfcards.END) < text.index(hfcards.ANCHOR)


# ---- S9 CITATION.cff -------------------------------------------------------------------------------------------------
CFF = hfcards.ollama.release_file("EXPORT-CITATION.cff")


def test_citation_cff():
    d = yaml.safe_load(CFF.read_text(encoding="utf-8"))
    # CFF 1.2.0 reference types (the schema allows "data", not "dataset"; the file was validated against the schema)
    assert [r["type"] for r in d["references"]] == ["data", "article"]
    assert d["cff-version"] == "1.2.0" and d["version"] == "1.0.0" and d["date-released"] == "2027-01-05"
    assert d["license"] == "Apache-2.0" and d["repository-code"] == "https://github.com/littleatomlabs/littlo"
    assert d["authors"] == [
        {
            "given-names": d["authors"][0][
                "given-names"
            ],  # the name itself is checked by the export scan's rule
            "family-names": d["authors"][0]["family-names"],
            "affiliation": "Little Atom Labs",
            "orcid": "https://orcid.org/0009-0002-2866-1129",
        }
    ]
    assert d["authors"][0]["given-names"] and d["authors"][0]["family-names"]
    assert re.fullmatch(r"https://orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", d["authors"][0]["orcid"])
    notice = (RELEASE / "NOTICE.md").read_text(encoding="utf-8")
    ds, paper = d["references"]
    assert ds["doi"] == "10.5281/zenodo.10371464" and f"doi       = {{{ds['doi']}}}" in notice
    assert ds["title"] in notice and paper["title"] in notice and ds["year"] == paper["year"] == 2023
    assert (
        paper["identifiers"] == [{"type": "other", "value": "arXiv:2311.11856"}]
        and "eprint        = {2311.11856}" in notice
    )
    names = [(x["given-names"], x["family-names"]) for x in ds["authors"]]
    assert names == [(x["given-names"], x["family-names"]) for x in paper["authors"]]
    assert "author    = {" + " and ".join(f"{f}, {g}" for g, f in names) + "}" in notice


# ---- S10 CHANGELOG ---------------------------------------------------------------------------------------------------
CHANGELOG = hfcards.ollama.release_file("EXPORT-CHANGELOG.md")


def test_changelog_numbers_are_manifest_values():
    text = CHANGELOG.read_text(encoding="utf-8")
    assert (
        "## [1.0.0] — 2027-01-05" in text
    )  # no excluded dataset named: the export scan (S11) checks every shipped file
    pairs = re.findall(r"test (?:f1_fatura_v1 )?(0\.\d+)\s*\(`(runs/manifests/[^`]+)`\)", text)
    assert len(pairs) == 3
    for value, path in pairs:
        m = json.loads((spec.CODE_ROOT / path).read_text(encoding="utf-8"))
        assert round(m["metrics"]["official"]["f1"]["value"], len(value) - 2) == float(value), (path, value)
    for path in re.findall(r"`((?:runs|prereg|release|oi)/[^`*]+)`", text):
        assert (spec.CODE_ROOT / path).exists(), path


def test_cff_and_changelog_ship_at_the_export_root():
    """Named EXPORT-* in the private repo like the README, NOTICE and LICENSE; the export build moves them to its root."""
    for name, root_name in (("EXPORT-CITATION.cff", "CITATION.cff"), ("EXPORT-CHANGELOG.md", "CHANGELOG.md")):
        assert hfcards.ollama.AT_EXPORT_ROOT[name] == root_name
        assert hfcards.ollama.release_file(name).name in (name, root_name)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_think_reason_matches_what_s7_saw(adapter):
    """S7: Ollama 0.40.22 renders -9B/-8B with the GGUF template (thinking unless off), -14B with our TEMPLATE (none)."""
    text = _readmes(adapter)["quantized"].read_text(encoding="utf-8")
    run = text.split("## Run with Ollama\n", 1)[1].split("```", 1)[0]
    opens_thinking = 'Ollama opens a "thinking" block' in run
    assert opens_thinking is (spec.ADAPTERS[adapter].base_key != "phi4")
    card = (RELEASE / hfcards.CARDS[adapter]).read_text(encoding="utf-8")
    assert ('Ollama\nopens a "thinking" block' in card) is opens_thinking


def test_a_failed_gate_is_reported(monkeypatch, tmp_path):
    """A manifest whose |ΔF1| is above its tolerance gives passed False, and the S8 check refuses to ship it."""
    real = hfcards.manifest_path

    def failing(adapter, artefact):
        p = real(adapter, artefact)
        if (adapter, artefact) != ("a-v1-f", "gguf-q4_k_m"):
            return p
        m = json.loads(p.read_text(encoding="utf-8"))
        m["metrics"]["official"]["f1"]["value"] = m["e25"]["reference_dev_f1"] - 0.05
        m["e25"]["abs_diff_f1"] = 0.05
        out = tmp_path / p.name
        out.write_text(json.dumps(m), encoding="utf-8")
        return out

    monkeypatch.setattr(hfcards, "manifest_path", failing)
    rows = hfcards.gate_rows("a-v1-f")
    assert [r["passed"] for r in rows] == [True, True, False]
    assert "a-v1-f: a gate failed, so its artefact must not ship" in hfcards.check()


def test_release_file_finds_the_export_root_copy(monkeypatch, tmp_path):
    """In the export, EXPORT-* files sit at the root under these names (the export build's rename map)."""
    from oi.e25 import ollama

    names = {
        "EXPORT-LICENSE",
        "EXPORT-NOTICE",
        "EXPORT-README.md",
        "EXPORT-CITATION.cff",
        "EXPORT-CHANGELOG.md",
    }
    assert set(ollama.AT_EXPORT_ROOT) == names
    assert all(v == k.removeprefix("EXPORT-") for k, v in ollama.AT_EXPORT_ROOT.items())
    rel = tmp_path / "release" / "fatura2"
    rel.mkdir(parents=True)
    (tmp_path / "LICENSE").write_text("x", encoding="utf-8")
    monkeypatch.setattr(ollama, "RELEASE", rel)
    assert ollama.release_file("EXPORT-LICENSE") == tmp_path / "LICENSE"
    (rel / "EXPORT-LICENSE").write_text("y", encoding="utf-8")
    assert ollama.release_file("EXPORT-LICENSE") == rel / "EXPORT-LICENSE"
    assert ollama.release_file("NOTICE.md") == rel / "NOTICE.md"


@pytest.mark.parametrize("adapter", list(hfcards.CARDS))
def test_ollama_rows_are_the_s7_manifests(adapter):
    """Each GGUF README and card cites the two S7 manifests of its own GGUFs (Ollama 0.40.22, 21 docs, both legs)."""
    rows = hfcards.ollama_rows(adapter)
    assert [r["quant"] for r in rows] == ["Q4_K_M", "Q8_0"]
    for r in rows:
        m = json.loads((spec.CODE_ROOT / r["manifest"]).read_text(encoding="utf-8"))
        assert m["run_id"] == r["run_id"] and m["artefact"]["adapter"] == adapter
        # S11: both legs re-ran at the freeze sha, on the Modelfile that sha ships
        assert m["legs"]["generate"]["pass"] is True and m["legs"]["chat"]["pass"] is True
        assert m["legs"]["generate"]["git_sha"] == m["artefact"]["modelfile_tested"]["git_sha"]
        for text in (hfcards.gguf_readme(adapter), hfcards.card_section(adapter)):
            assert r["manifest"] in text


def test_ollama_rows_refuse_another_version(monkeypatch, tmp_path):
    real = hfcards.MANIFESTS
    for f in real.glob("E25-train-*a-v1-f*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        if f.name.startswith("E25-train-s7-ollama-a-v1-f-q8_0"):
            m["ollama"]["version"] = "0.41.0"
        (tmp_path / f.name).write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.setattr(hfcards, "MANIFESTS", tmp_path)
    with pytest.raises(ValueError, match="q8_0"):
        hfcards.ollama_rows("a-v1-f")


def test_ollama_rows_refuse_another_gguf(monkeypatch, tmp_path):
    for f in hfcards.MANIFESTS.glob("E25-train-*a-v1-f*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        if f.name.startswith("E25-train-s7-ollama-a-v1-f-q4_k_m"):
            m["artefact"]["gguf_sha256"] = "0" * 64
        (tmp_path / f.name).write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.setattr(hfcards, "MANIFESTS", tmp_path)
    with pytest.raises(ValueError, match="q4_k_m"):
        hfcards.ollama_rows("a-v1-f")


def test_hfverify_reads_the_manifests_not_the_generator():
    """The independent check flags values that are wrong in the rendered text, whatever the generator did."""
    from oi.e25 import hfverify

    a = "e22-phi4-stack-d"
    gguf, merged = hfcards.gguf_readme(a), hfcards.merged_readme(a)
    card = hfcards.with_card_section(a, (RELEASE / hfcards.CARDS[a]).read_text(encoding="utf-8"))
    assert hfverify.verify(a, "gguf", gguf) == [] and hfverify.verify(a, "merged", merged) == []
    assert hfverify.verify(a, "card", card) == []
    rows = [r for r in hfcards.gate_rows(a) if r["kind"] == "gguf"]
    swapped = (
        gguf.replace(rows[0]["sha256"], "X")
        .replace(rows[1]["sha256"], rows[0]["sha256"])
        .replace("X", rows[1]["sha256"])
    )
    assert any("file table differs" in p for p in hfverify.verify(a, "gguf", swapped))
    assert any(
        "is Apache-2.0" in p for p in hfverify.verify(a, "gguf", gguf.replace("is MIT;", "is Apache-2.0;"))
    )
    assert any(
        "Ollama" in p
        for p in hfverify.verify(a, "card", card.replace("versions 0.40.22 and", "versions 0.40.21 and"))
    )
    assert any(
        "dev note" in p
        for p in hfverify.verify(a, "merged", merged.replace("(1,400 documents", "(1,500 documents"))
    )


@pytest.mark.parametrize(
    "path, value",
    [
        (("pass",), False),
        (("legs", "generate", "pass"), False),
        (("legs", "chat", "pass"), False),
        (("n_docs",), 20),
        (("legs", "generate", "n_raw_equal"), 20),
        (("legs", "chat", "n_chat_equal_raw"), 20),
        (("legs", "generate", "prompt_ids_equal_s6"), 20),
        (("legs", "generate", "vs_s6_cuda", "n_templated_equal_s6"), 20),
        (("ollama", "think"), True),
        (("ollama", "version"), "0.41.0"),
        (("artefact", "ollama_model"), "littleatomlabs/littlo-invoice-fatura2-9b:q8_0"),
        (("artefact", "gguf_sha256"), "0" * 64),
    ],
)
def test_ollama_rows_refuse_each_bad_field(monkeypatch, tmp_path, path, value):
    """Every guard in ollama_rows fails on its own field (A Q4_K_M manifest changed, all else real)."""
    for f in hfcards.MANIFESTS.glob("E25-train-*a-v1-f*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        if f.name.startswith("E25-train-s7-ollama-a-v1-f-q4_k_m"):
            d = m
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
        (tmp_path / f.name).write_text(json.dumps(m), encoding="utf-8")
    monkeypatch.setattr(hfcards, "MANIFESTS", tmp_path)
    with pytest.raises(ValueError, match="q4_k_m"):
        hfcards.ollama_rows("a-v1-f")


@pytest.mark.parametrize(
    "adapter, words", [("a-v1-f", "built into the GGUF"), ("e22-phi4-stack-d", "in our Modelfile")]
)
def test_ollama_line_names_the_template_s7_recorded(adapter, words):
    """The 9B/8B prompt came from the GGUF's chat template, the 14B's from our Modelfile (S7 template_source)."""
    from oi.e25 import hfverify

    text = hfcards.gguf_readme(adapter)
    assert f"the template {words}" in text or f"the chat template {words}" in text
    other = {"a-v1-f": ("the chat template built into the GGUF", "the template in our Modelfile")}.get(
        adapter, ("the template in our Modelfile", "the chat template built into the GGUF")
    )
    assert any("template S7 recorded" in p for p in hfverify.verify(adapter, "gguf", text.replace(*other)))


def test_copyright_line_everywhere():
    """The owner line is the project's current one; no file under release/fatura2 keeps the old one (wrapped or not)."""
    from oi.e25 import hfverify

    for name in ("NOTICE.md", "EXPORT-NOTICE"):
        assert (
            hfverify.copyright_problems(name, hfcards.ollama.release_file(name).read_text(encoding="utf-8"))
            == []
        )
    for p in sorted(RELEASE.rglob("*")):
        if p.is_file() and not p.name.startswith("LICENSE-base"):
            flat = re.sub(r"\s+", " ", p.read_text(encoding="utf-8", errors="replace"))
            assert hfverify.OLD_COPYRIGHT not in flat, p.name


def test_thinking_reason_follows_the_s7_template():
    """The run paragraph's reason (cards, GGUF READMEs, code README) fits the template S7 recorded per size."""
    from oi.e25 import hfverify

    readme = hfcards.ollama.release_file("EXPORT-README.md").read_text(encoding="utf-8")
    assert hfverify.readme_reason_problems(readme) == []
    assert hfverify.readme_reason_problems(
        readme.replace("for the 9B and 8B models", "for the 9B and 14B models")
    )
    a = "e22-phi4-stack-d"
    card = hfcards.with_card_section(a, (RELEASE / hfcards.CARDS[a]).read_text(encoding="utf-8"))
    assert hfverify.verify(a, "card", card) == []
    h15 = card.replace("the Modelfile's own template", "the GGUF's built-in template", 1)
    assert any("thinking-off reason" in p for p in hfverify.verify(a, "card", h15))
    g = hfcards.gguf_readme("a-v1-f")
    assert any(
        "thinking-off reason" in p
        for p in hfverify.verify(
            "a-v1-f", "gguf", g.replace(hfcards.think_reason("a-v1-f"), hfcards.think_reason(a))
        )
    )


def test_no_draft_banner_and_manifest_paths_resolve():
    """No file under release/fatura2 keeps the draft banner; each card and README that cites runs/manifests/
    names the code repository."""
    from oi.e25 import hfverify

    for p in sorted(RELEASE.rglob("*")):
        if p.is_file() and not p.name.startswith("LICENSE-base"):
            text = p.read_text(encoding="utf-8", errors="replace")
            assert hfverify.BANNER not in text, p.name
    for a in hfcards.CARDS:
        for text in (
            hfcards.merged_readme(a),
            hfcards.gguf_readme(a),
            (RELEASE / hfcards.CARDS[a]).read_text("utf-8"),
        ):
            assert hfverify.freeze_problems(a, text) == []
    good = hfcards.gguf_readme("a-v1-f")
    for wrong in (
        "elsewhere",
        hfverify.CODE_REPO + "-x",
        hfverify.CODE_REPO + "2",
        hfverify.CODE_REPO + "/sub",
    ):
        bad = good.replace(hfverify.CODE_REPO, wrong)
        assert any("code repository" in p for p in hfverify.freeze_problems("x", bad)), wrong


def test_cards_cite_only_current_s7_runs():
    """The cards cite the S11 re-runs (frozen Modelfiles); each superseded S7 manifest names its successor,
    each current one tested the Modelfile shipped in release/fatura2/ollama, and citing a superseded run fails."""
    import hashlib

    from oi.e25 import hfverify

    current, old = [], []
    for f in sorted(hfcards.MANIFESTS.glob("E25-train-s7-ollama-*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        (old if "superseded_by" in m else current).append((f, m))
    assert len(current) == 6 and len(old) == 6
    names = {f.stem for f, _ in current}
    for _, m in old:
        assert m["superseded_by"] in names
    from oi.e25 import rename

    for _, m in current:
        a = m["artefact"]
        mt = a["modelfile_tested"]
        p = spec.CODE_ROOT / mt["path"]
        assert mt["sha256"] == a["modelfile_sha256"]
        # Family rename: the shipped file is either the tested bytes or, via the rename record, the tested text renamed
        assert hashlib.sha256(p.read_bytes()).hexdigest() == mt["sha256"] or rename.modelfile_ok(
            a["adapter"], a["quant"], mt["sha256"], p
        )
    card = (RELEASE / hfcards.CARDS["a-v1-f"]).read_text("utf-8")
    cur = next(
        m for _, m in current if m["artefact"]["adapter"] == "a-v1-f" and m["artefact"]["quant"] == "Q8_0"
    )
    prev = next(m for _, m in old if m["superseded_by"] == cur["run_id"])
    assert cur["run_id"] in card and prev["run_id"] not in card
    stale = card.replace(cur["run_id"], prev["run_id"])
    assert any("current passing" in p for p in hfverify.verify("a-v1-f", "card", stale))


def test_s8_check_refuses_a_modelfile_s7_did_not_test(monkeypatch, tmp_path):
    """A shipped Modelfile that is neither the bytes the cited S7 run tested nor (via RENAME-FAMILY.json) that text with
    only the family name changed fails hfverify, so the push-time S8 check (not only this test file) catches a NOTICE
    edit + Modelfile regeneration after S7. The edit is made in a copy of the tree, never in the real file."""
    import shutil

    from oi.e25 import hfverify

    readme = hfcards.gguf_readme("a-v1-f")
    assert hfverify.verify("a-v1-f", "gguf", readme) == []
    (tmp_path / "runs").symlink_to(spec.CODE_ROOT / "runs")
    shutil.copytree(RELEASE / "ollama", tmp_path / "release/fatura2/ollama")
    mf = tmp_path / "release/fatura2/ollama/Modelfile-9B-Q8_0"
    mf.write_bytes(mf.read_bytes() + b"# one extra line after S7\n")
    monkeypatch.setattr(hfverify, "CODE", tmp_path)
    assert any("tested a Modelfile other than" in p for p in hfverify.verify("a-v1-f", "gguf", readme))


def test_s7_rerun_record_repeats_the_cited_manifests(monkeypatch, tmp_path):
    """0.40.24 may stand beside the S7 version only while the rerun record repeats this text's own S7
    manifests with the same outputs; a record that misses a page, or covers another GGUF, makes it a stray version."""
    from oi.e25 import hfverify

    rec = json.loads(hfcards.S7_RERUN.read_text(encoding="utf-8"))
    for a in ADAPTERS:
        got = {r["repeats_manifest"] for r in rec["rows"] if r["adapter"] == a}
        assert got == {r["manifest"] for r in hfcards.ollama_rows(a)}
    a = "granite-stack-d"
    g = hfcards.gguf_readme(a)
    assert hfverify.verify(a, "gguf", g) == []
    for field, value in (("n_output_equal_0_40_22", 20), ("gguf_sha256", "0" * 64), ("chat_pass", False)):
        bad = json.loads(json.dumps(rec))
        next(r for r in bad["rows"] if r["adapter"] == a)[field] = value
        f = tmp_path / f"{field}.json"
        f.write_text(json.dumps(bad))
        monkeypatch.setattr(hfverify, "S7_RERUN", f)
        assert any("0.40.24" in p for p in hfverify.verify(a, "gguf", g)), field


def test_release_markdown_code_blocks_pass_ruff_format():
    """The export's `make check` runs `ruff format --check .`, and ruff formats the Python blocks inside Markdown too: a
    card or README whose code block is not in ruff's form fails the public check (rc2 export, 23 Dec)."""
    import shutil
    import subprocess

    ruff = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    if not Path(ruff).exists():
        pytest.skip("ruff not installed")
    root = Path(__file__).resolve().parents[1]
    files = sorted(str(p) for p in (root / "release").rglob("*.md"))
    out = subprocess.run([ruff, "format", "--check", *files], cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


CARD_FILE = {
    "a-v1-f": "MODEL_CARD-a-v1-f.md",
    "granite-stack-d": "MODEL_CARD-granite-stack-d.md",
    "e22-phi4-stack-d": "MODEL_CARD-phi-4-stack-d.md",
}


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_gguf_weak_spots_only_on_gguf_pages(adapter):
    """r029 S8 (GGUF pages only, not merged/): each GGUF page repeats its card's weak spots once, the merged/
    pages don't, and every number in the text is in the model card, so the copy cannot drift from the card."""
    weak = hfcards.WEAK[adapter]
    g, m = hfcards.gguf_readme(adapter), hfcards.merged_readme(adapter)
    assert g.count(hfcards.WEAK_LEAD) == 1 and g.count(weak) == 1
    assert hfcards.WEAK_LEAD not in m and weak not in m
    assert g.index(hfcards.WEAK_LEAD) < g.index(weak)
    card = (RELEASE / CARD_FILE[adapter]).read_text(encoding="utf-8")
    for num in re.findall(r"\d[\d,./\u2013-]*\d|\d", weak):
        assert num in card, (adapter, num)
